"""Clean-state circuit geometry and local Pauli basis selection."""
from functools import reduce
from itertools import product
from pathlib import Path

import numpy as np
import torch

from circuit import simulate_final_state
from pauli_pool import build_pool, pauli_coefficients

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.diag([1, -1j]).astype(complex)
_ROT = {1: _H, 2: _H @ _SDG, 3: np.eye(2, dtype=complex)}
_ARCHITECTURES = {"mnist": (5, 12), "bloodmnist": (8, 8)}


def load_frozen_model(input_root: Path, dataset: str, seed: int):
    """Load the unified-cohort tensor checkpoint, including NumPy scalar metadata."""
    checkpoint = input_root / "checkpoints" / f"{dataset}_seed{seed}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing unified-cohort checkpoint: {checkpoint}")
    n_qubits, layer = _ARCHITECTURES[dataset]
    allowed = [np.dtype, np._core.multiarray.scalar, np.dtypes.Float32DType, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(allowed):
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (model.get("pipeline_version") != "qst_major_v1_unified_pca"
            or model.get("dataset") != dataset or model.get("seed") != seed
            or (model["n_qubits"], model["layer"]) != (n_qubits, layer)):
        raise ValueError(f"Incompatible checkpoint for the unified classifier cohort: {checkpoint}")
    return model


def hermitian_log(rho: np.ndarray, eig_floor: float = 1e-14) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    w = np.clip(w, eig_floor, None)
    return (v * np.log(w)) @ v.conj().T


def von_neumann_entropy(rho: np.ndarray, eig_floor: float = 1e-15) -> float:
    w = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    w = w[w > eig_floor]
    return float(-np.sum(w * np.log(w)))


def svd_rank(s: np.ndarray, tol: float) -> int:
    """Safe numerical rank helper immune to empty (size=0) or all-zero singular value arrays."""
    if s.size == 0:
        return 0
    s0 = float(s[0])
    if s0 <= 0.0:
        return 0
    return int((s > tol * s0).sum())


def state_and_jacobian_clean(x_input: torch.Tensor, theta: torch.Tensor, n_qubits: int, layer: int, ring_pairs: list):
    """Computes clean output statevector psi (2^n,) complex128 and exact parameter
    Jacobian dpsi/dtheta (2^n, n_params) complex128 for a single input sample (1, feat_dim)."""
    x_in = x_input.detach().clone().double()
    if x_in.ndim == 1:
        x_in = x_in.unsqueeze(0)
    w0 = theta.detach().clone().double()

    def psi_realimag(w):
        st = simulate_final_state(x_in, w, n_qubits, layer, ring_pairs).reshape(-1)
        return torch.cat([st.real, st.imag], dim=0)

    with torch.no_grad():
        st0 = simulate_final_state(x_in, w0, n_qubits, layer, ring_pairs).reshape(-1).cpu().numpy()

    try:
        J_ri = torch.autograd.functional.jacobian(psi_realimag, w0, vectorize=True).cpu().numpy()
    except Exception:
        J_ri = torch.autograd.functional.jacobian(psi_realimag, w0, vectorize=False).cpu().numpy()

    dim = 2 ** n_qubits
    dpsi = J_ri[:dim, :] + 1j * J_ri[dim:, :]
    return st0, dpsi


def reduced_rho_and_jac(psi: np.ndarray, dpsi: np.ndarray, n_qubits: int, keep_qubits, diag_u: np.ndarray = None):
    """Computes exact reduced density matrix rho_A (d_A, d_A) and parameter Jacobian
    jac_A (d_A, d_A, p) for either an integer prefix `n_a` or an explicit list `keep_qubits`."""
    if diag_u is not None:
        psi = diag_u * psi
        dpsi = diag_u[:, None] * dpsi

    if isinstance(keep_qubits, int):
        n_a = keep_qubits
        dim_a = 2 ** n_a
        dim_b = 2 ** (n_qubits - n_a)
        M = psi.reshape(dim_a, dim_b)
        dM = dpsi.reshape(dim_a, dim_b, -1)
    else:
        keep_list = list(keep_qubits)
        trace_list = [q for q in range(n_qubits) if q not in keep_list]
        perm = keep_list + trace_list
        dim_a = 2 ** len(keep_list)
        dim_b = 2 ** len(trace_list)
        p = dpsi.shape[1]
        M = psi.reshape([2] * n_qubits).transpose(perm).reshape(dim_a, dim_b)
        dM = dpsi.reshape([2] * n_qubits + [p]).transpose(perm + [n_qubits]).reshape(dim_a, dim_b, p)

    rho_A = M @ M.conj().T
    term1 = np.einsum("abp,cb->acp", dM, M.conj())
    jac_A = term1 + term1.conj().transpose(1, 0, 2)
    return rho_A, jac_A


class ConstrainedBasisMeasurer:
    r"""Explicitly basis-constrained local Pauli measurement simulator (M_bases << 3^{n_a}).
    Strictly restricts quantum readout to ONLY `chosen_bases` out of {X,Y,Z}^{n_a} \ {Z^{n_a}};
    operators outside QWC(chosen_bases) receive ZERO shots and ZERO information."""
    def __init__(self, pool):
        self.n_a, self.d, self.n_ops = pool.a, pool.d, len(pool.all_tuples)
        self.pool = pool
        all_bts = [bt for bt in product((1, 2, 3), repeat=self.n_a) if bt != (3,) * self.n_a]
        self.basis_tuples = all_bts
        self.n_nonz_bases = len(all_bts)
        self.U_all = np.stack([reduce(np.kron, (_ROT[b] for b in bt)) for bt in all_bts], axis=0)

        shifts = np.arange(self.n_a - 1, -1, -1)
        bits = (np.arange(self.d)[:, None] >> shifts[None, :]) & 1
        signs = 1.0 - 2.0 * bits

        self.basis_offdiag_ops = []
        self.basis_op_signs = []
        off_set = set(pool.offdiag_idx)
        for bt in all_bts:
            ops, s_rows = [], []
            for gi, t in enumerate(pool.all_tuples):
                if gi in off_set and all(x == 0 or x == bt[q] for q, x in enumerate(t)):
                    sup = [q for q, x in enumerate(t) if x != 0]
                    ops.append(gi)
                    s_rows.append(np.prod(signs[:, sup], axis=1))
            self.basis_offdiag_ops.append(ops)
            self.basis_op_signs.append(np.stack(s_rows, axis=0))

    def select_bases_diagnostic_model(self, E: np.ndarray, M0: np.ndarray, g_coef: np.ndarray, m_bases: int) -> list[int]:
        """Greedily selects m_bases local Pauli bases minimizing remaining model-restricted
        blind gradient ||r_{D,C}||; once ||r_{D,C}|| reaches 0, breaks ties by maximizing
        newly covered tangent leverage trace Tr(E_new^T E_new)."""
        chosen = []
        cov_ops = set(self.pool.diag_idx)
        M_cur = M0.copy()
        for _ in range(m_bases):
            rem_blind = float(np.linalg.norm(M_cur.T @ g_coef)) if M_cur.shape[1] > 0 else 0.0
            if rem_blind > 1e-10:
                best_b, best_rem = None, np.inf
                vg = M_cur.T @ g_coef
                for bi in range(self.n_nonz_bases):
                    if bi in chosen:
                        continue
                    new_ops = [gi for gi in self.basis_offdiag_ops[bi] if gi not in cov_ops]
                    if not new_ops:
                        continue
                    B_rows = M_cur[new_ops, :]
                    _, sb, vhb = np.linalg.svd(B_rows, full_matrices=True)
                    rb = int((sb > 1e-6 * max(float(sb[0]), 1e-300)).sum()) if sb.size > 0 else 0
                    N_sub = vhb.T[:, rb:]
                    rn = float(np.linalg.norm(N_sub.T @ vg)) if N_sub.shape[1] > 0 else 0.0
                    if rn < best_rem:
                        best_rem, best_b = rn, bi
            else:
                # Tangent-leverage trace tie-breaker once first-order blindness reaches 0
                best_b, best_gain = None, -1.0
                e_lev = np.einsum("ij,ij->i", E, E)
                for bi in range(self.n_nonz_bases):
                    if bi in chosen:
                        continue
                    new_ops = [gi for gi in self.basis_offdiag_ops[bi] if gi not in cov_ops]
                    gain = float(np.sum(e_lev[new_ops])) if new_ops else 0.0
                    if gain > best_gain:
                        best_gain, best_b = gain, bi
            if best_b is None:
                best_b = next(bi for bi in range(self.n_nonz_bases) if bi not in chosen)
            chosen.append(best_b)
            cov_ops.update(self.basis_offdiag_ops[best_b])
            A_all = E[sorted(cov_ops), :]
            _, sa, vha = np.linalg.svd(A_all, full_matrices=True)
            ra = int((sa > 1e-6 * max(float(sa[0]), 1e-300)).sum()) if sa.size > 0 else 0
            N_all = vha.T[:, ra:]
            M_cur = E @ N_all if N_all.shape[1] > 0 else np.zeros((E.shape[0], 0))
        return chosen
