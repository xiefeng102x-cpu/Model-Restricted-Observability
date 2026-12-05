"""Frozen six-qubit VQE statevector evaluation."""
import torch

N_QUBITS = 6
L_REP_LAYERS = 6


def ry_matrix(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])


def rz_matrix(theta):
    e_m = torch.exp(-1j * theta / 2)
    e_p = torch.exp(1j * theta / 2)
    z = torch.zeros((), dtype=torch.complex128)
    return torch.stack([torch.stack([e_m, z]), torch.stack([z, e_p])])


def apply_single_qubit_gate(state, gate, qubit, n_qubits):
    axis = qubit
    state = torch.movedim(state, axis, 0)
    shape = state.shape
    state = state.reshape(2, -1)
    state = torch.einsum("ij,jk->ik", gate.to(state.dtype), state)
    state = state.reshape(shape)
    state = torch.movedim(state, 0, axis)
    return state


def apply_cnot(state, control, target, n_qubits):
    state = torch.movedim(state, (control, target), (0, 1))
    s0 = state[0].clone()
    s1 = state[1].clone()
    new_s1 = torch.flip(s1, dims=[0])
    state = torch.stack([s0, new_s1], dim=0)
    state = torch.movedim(state, (0, 1), (control, target))
    return state


def simulate_rep_state(theta_rep, n_qubits, n_layers):
    state = torch.zeros((2,) * n_qubits, dtype=torch.complex128)
    state.reshape(-1)[0] = 1.0
    wr = theta_rep.reshape(n_layers, n_qubits, 2)
    for l in range(n_layers):
        for q in range(n_qubits):
            g_ry = ry_matrix(wr[l, q, 0].to(torch.float64)).to(torch.complex128)
            state = apply_single_qubit_gate(state, g_ry, q, n_qubits)
            g_rz = rz_matrix(wr[l, q, 1].to(torch.float64))
            state = apply_single_qubit_gate(state, g_rz, q, n_qubits)
        for q in range(n_qubits):
            state = apply_cnot(state, q, (q + 1) % n_qubits, n_qubits)
    return state
