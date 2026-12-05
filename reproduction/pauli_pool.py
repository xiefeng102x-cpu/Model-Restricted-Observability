"""Ordered Pauli operators and Hilbert--Schmidt coefficients."""
from dataclasses import dataclass
from functools import reduce
from itertools import product

import numpy as np

_PAULI = {
    0: np.eye(2, dtype=complex),
    1: np.array([[0, 1], [1, 0]], dtype=complex),
    2: np.array([[0, -1j], [1j, 0]], dtype=complex),
    3: np.array([[1, 0], [0, -1]], dtype=complex),
}
_LABEL = {0: "I", 1: "X", 2: "Y", 3: "Z"}



@dataclass
class PauliPool:
    a: int
    d: int
    diag_idx: list          # indices into `all_tuples` classified as S0 (diagonal)
    offdiag_idx: list       # indices into `all_tuples` classified as C0 (candidates)
    all_tuples: list        # every nontrivial (non-identity) index tuple, length 4^a-1
    all_matrices: np.ndarray  # shape (4^a-1, d, d), complex128
    all_labels: list


def _string_label(idx_tuple):
    return "".join(_LABEL[i] for i in idx_tuple)


def _pauli_matrix(idx_tuple):
    return reduce(np.kron, (_PAULI[i] for i in idx_tuple))


def build_pool(a: int) -> PauliPool:
    d = 2**a
    all_tuples = [t for t in product(range(4), repeat=a) if any(x != 0 for x in t)]
    diag_idx, offdiag_idx = [], []
    for i, t in enumerate(all_tuples):
        is_diagonal = all(x in (0, 3) for x in t)
        (diag_idx if is_diagonal else offdiag_idx).append(i)

    n_diag_expected = 2**a - 1
    n_offdiag_expected = 4**a - 2**a
    assert len(diag_idx) == n_diag_expected, (len(diag_idx), n_diag_expected)
    assert len(offdiag_idx) == n_offdiag_expected, (len(offdiag_idx), n_offdiag_expected)

    matrices = np.stack([_pauli_matrix(t) for t in all_tuples], axis=0)
    labels = [_string_label(t) for t in all_tuples]
    return PauliPool(
        a=a, d=d, diag_idx=diag_idx, offdiag_idx=offdiag_idx,
        all_tuples=all_tuples, all_matrices=matrices, all_labels=labels,
    )


def pauli_coefficients(mats: np.ndarray, all_matrices: np.ndarray) -> np.ndarray:
    """mats: (..., d, d) complex Hermitian. all_matrices: (n_ops, d, d), the
    full nontrivial Pauli basis (candidates.pauli_pool.PauliPool.all_matrices).
    Returns real (..., n_ops), coef_m = Tr[P_m @ H] / sqrt(d)."""
    d = all_matrices.shape[-1]
    coef = np.einsum("mij,...ji->...m", all_matrices, mats) / np.sqrt(d)
    return coef.real
