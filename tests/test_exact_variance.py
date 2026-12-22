"""Tests for the exact variance formula: against p_to_j, and against actual circuits."""

import itertools
import random

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from src.ansatz import get_num_hea_params, hardware_efficient_ansatz
from src.exact_variance import ExactVariance, FastPauliToBasis, irreducible_poly, is_irreducible, str_to_pauli
from src.hamiltonians import build_all_to_all_dm_hamiltonian, build_tfim_hamiltonian
from src.mub_weights import compute_mub_weights
from src.pauli_to_j import p_to_j, pauli_to_xz, solve_j
from src.state_preparation import prepare_mub_state


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_fast_map_matches_p_to_j_on_every_pauli(n):
    basis = FastPauliToBasis(n)
    for chars in itertools.product("IXYZ", repeat=n):
        s = "".join(chars)
        if set(s) != {"I"}:
            assert basis(str_to_pauli(s)) == p_to_j(s), s


@pytest.mark.parametrize("n, samples", [(8, 100), (16, 40), (30, 15), (100, 4)])
def test_fast_map_matches_solve_j_on_random_paulis(n, samples):
    rng = random.Random(n)
    basis = FastPauliToBasis(n)
    for _ in range(samples):
        s = "".join(rng.choice("IXYZ") for _ in range(n))
        assert basis(str_to_pauli(s)) == solve_j(*pauli_to_xz(s), poly=basis.poly), s


def test_irreducibility():
    assert is_irreducible(0b111) and is_irreducible(0b100011011)
    assert not is_irreducible(0b101) and not is_irreducible(0b10101)  # (x+1)^2, (x^2+x+1)^2
    assert irreducible_poly(100).bit_length() == 101


@pytest.mark.parametrize("build", [build_tfim_hamiltonian, build_all_to_all_dm_hamiltonian])
@pytest.mark.parametrize("n", [2, 3])
def test_formula_matches_circuits_for_every_parameter(build, n):
    """Average the squared gradient over ALL ensemble states, instead of sampling them."""
    layers = 2
    H = build(n)
    params = pnp.zeros(get_num_hea_params(n, layers, "ryrz"), requires_grad=True)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def cost(p, j, k):
        prepare_mub_state(n, j, k, wires=range(n))
        hardware_efficient_ansatz(p, wires=range(n), layers=layers, gate_set="ryrz")
        return qml.expval(H)

    mean, second = 0.0, 0.0
    for j, w in compute_mub_weights(H, p_to_j).items():
        for k in range(2**n):
            g = np.asarray(qml.grad(lambda p: cost(p, j, k))(params))
            mean = mean + w / 2**n * g
            second = second + w / 2**n * g**2

    v = ExactVariance(H, n).ansatz_variances()
    exact = []
    for layer in range(layers + 1):
        ry = v["ry_odd"] if layer % 2 else v["ry_even"]
        for q in range(n):
            exact += [ry[q], v["rz"][q]]

    np.testing.assert_allclose(mean, 0, atol=1e-10)
    np.testing.assert_allclose(second, exact, atol=1e-10)
    assert np.isclose(ExactVariance(H, n).mean_over_parameters(layers), np.mean(second))


@pytest.mark.parametrize("n", [5, 16, 100])
def test_tfim_closed_form(n):
    assert np.isclose(ExactVariance(build_tfim_hamiltonian(n), n).theta1(), (n - 1) / (2 * n - 1))
