"""Statevector evolution for the frozen classifier circuit."""
import torch


def ry_matrix(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])


def rz_matrix(theta):
    e_m = torch.exp(-1j * theta / 2)
    e_p = torch.exp(1j * theta / 2)
    z = torch.zeros((), dtype=torch.complex128)
    return torch.stack([torch.stack([e_m, z]), torch.stack([z, e_p])])


def apply_single_qubit_gate(state, gate, qubit, n_qubits):
    axis = qubit + 1
    state = torch.movedim(state, axis, 1)
    shape = state.shape
    state = state.reshape(shape[0], 2, -1)
    state = torch.einsum("ij,bjk->bik", gate.to(state.dtype), state)
    state = state.reshape(shape)
    state = torch.movedim(state, 1, axis)
    return state


def apply_cnot(state, control, target, n_qubits):
    c_axis, t_axis = control + 1, target + 1
    state = torch.movedim(state, (c_axis, t_axis), (1, 2))
    s0 = state[:, 0, :].clone()
    s1 = state[:, 1, :].clone()
    new_s1 = torch.flip(s1, dims=[1])
    state = torch.stack([s0, new_s1], dim=1)
    state = torch.movedim(state, (1, 2), (c_axis, t_axis))
    return state


def simulate_final_state(x_batch, weights, n_qubits, n_layers, entangling_pairs):
    B = x_batch.shape[0]
    norm = x_batch.norm(dim=-1, keepdim=True) + 1e-12
    amp = (x_batch / norm).to(torch.complex128)
    state = amp.reshape((B,) + (2,) * n_qubits)
    wr = weights.reshape(n_layers, n_qubits, 2)
    for l in range(n_layers):
        for q in range(n_qubits):
            g_ry = ry_matrix(wr[l, q, 0].to(torch.float64)).to(torch.complex128)
            state = apply_single_qubit_gate(state, g_ry, q, n_qubits)
            g_rz = rz_matrix(wr[l, q, 1].to(torch.float64))
            state = apply_single_qubit_gate(state, g_rz, q, n_qubits)
        for (c, t) in entangling_pairs:
            state = apply_cnot(state, c, t, n_qubits)
    return state
