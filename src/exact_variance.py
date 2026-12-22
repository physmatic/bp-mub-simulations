"""Exact gradient variance of the weighted MUB ensemble at theta = 0.

Evaluates the identity

    Var[d_m C(0)] = sum_j w_j * sum_{P : P~ in S_j} c_P^2 ,   P~ = -(i/2) [V_m, P],

directly from the Pauli strings of the Hamiltonian. No state, circuit or MUB is ever
built, so it runs at n = 100, far beyond state-vector simulation.

Pauli strings are pairs of integers (x, z): bit q of x (z) is set if qubit q carries an
X or Y (Z or Y). Signs are dropped: they do not affect the variance.
"""

from typing import Dict, Tuple, Union

import pennylane as qml

from .consts import IRREDUCIBLE_POLYS
from .mub_weights import op_to_pauli_str

Pauli = Tuple[int, int]
Basis = Union[int, float]


# --- Arithmetic in GF(2)[x]: a polynomial is an integer whose bits are the coefficients ---

def _parity(a: int) -> int:
    return bin(a).count("1") & 1


def _poly_mod(a: int, p: int) -> int:
    d = p.bit_length()
    while a.bit_length() >= d:
        a ^= p << (a.bit_length() - d)
    return a


def _poly_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


def _poly_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, _poly_mod(a, b)
    return a


def is_irreducible(p: int) -> bool:
    """Rabin's irreducibility test over GF(2)."""
    n = p.bit_length() - 1

    def frobenius(k: int) -> int:  # x^(2^k) mod p
        t = _poly_mod(2, p)
        for _ in range(k):
            t = _poly_mod(_poly_mul(t, t), p)
        return t

    primes = [q for q in range(2, n + 1) if n % q == 0 and all(q % r for r in range(2, q))]
    return frobenius(n) == _poly_mod(2, p) and all(
        _poly_gcd(p, frobenius(n // q) ^ 2) == 1 for q in primes
    )


def irreducible_poly(n: int) -> int:
    """The project's polynomial for n <= 16; otherwise the first irreducible trinomial or pentanomial."""
    if n in IRREDUCIBLE_POLYS:
        return IRREDUCIBLE_POLYS[n]
    for a in range(1, n):
        p = 1 << n | 1 << a | 1
        if is_irreducible(p):
            return p
    for a in range(3, n):
        for b in range(2, a):
            for c in range(1, b):
                p = 1 << n | 1 << a | 1 << b | 1 << c | 1
                if is_irreducible(p):
                    return p
    raise ValueError(f"No irreducible trinomial or pentanomial of degree {n}")


class FastPauliToBasis:
    """Same map as `pauli_to_j.p_to_j`, fast enough for ~10^5 strings on 100 qubits.

    z = M(j) x means z_l = Tr(j * x * alpha^l). Let y be the field element with
    Tr(y * alpha^l) = z_l (a fixed linear map of z). Then j = y / x.
    """

    def __init__(self, n: int):
        self.n = n
        self.poly = p = irreducible_poly(n)

        powers = [1]
        for _ in range(2 * n):
            powers.append(_poly_mod(powers[-1] << 1, p))

        def trace(a: int) -> int:
            t = 0
            for _ in range(n):
                t ^= a
                a = _poly_mod(_poly_mul(a, a), p)
            return t

        trace_mask = sum(trace(powers[i]) << i for i in range(n))
        tr = [_parity(a & trace_mask) for a in powers]

        # Invert the trace matrix T_{lm} = Tr(alpha^(l+m)); rows are integers
        rows = [[sum(tr[l + m] << m for m in range(n)), 1 << l] for l in range(n)]
        for c in range(n):
            i = next(i for i in range(c, n) if rows[i][0] >> c & 1)
            rows[c], rows[i] = rows[i], rows[c]
            for i in range(n):
                if i != c and rows[i][0] >> c & 1:
                    rows[i][0] ^= rows[c][0]
                    rows[i][1] ^= rows[c][1]
        self._dual = [r[1] for r in rows]
        self._inverses: Dict[int, int] = {}

    def _inverse(self, a: int) -> int:
        if a not in self._inverses:
            u, v, g, h = a, self.poly, 1, 0
            while u != 1:
                d = u.bit_length() - v.bit_length()
                if d < 0:
                    u, v, g, h, d = v, u, h, g, -d
                u ^= v << d
                g ^= h << d
            self._inverses[a] = _poly_mod(g, self.poly)
        return self._inverses[a]

    def __call__(self, pauli: Pauli) -> Basis:
        x, z = pauli
        if x == 0:
            return float("inf")
        y = sum(_parity(row & z) << i for i, row in enumerate(self._dual))
        return _poly_mod(_poly_mul(y, self._inverse(x)), self.poly)


# --- Pauli strings ---

def str_to_pauli(s: str) -> Pauli:
    """'XYZI' -> (x, z), with character q acting on qubit q."""
    x = sum(1 << q for q, c in enumerate(s) if c in "XY")
    z = sum(1 << q for q, c in enumerate(s) if c in "ZY")
    return x, z


def hamiltonian_terms(H: qml.Hamiltonian, n: int) -> Dict[Pauli, float]:
    """{(x, z): c_P} for the non-identity terms of H."""
    terms: Dict[Pauli, float] = {}
    for c, op in zip(*H.terms()):
        p = str_to_pauli(op_to_pauli_str(op, range(n)))
        if p != (0, 0):
            terms[p] = terms.get(p, 0.0) + float(c)
    return {p: c for p, c in terms.items() if c != 0.0}


def conjugate_by_cz_chain(p: Pauli, n: int) -> Pauli:
    """C P C, up to sign, for the CZ chain C = CZ(0,1) CZ(1,2) ... used in the ansatz."""
    x, z = p
    mask = (1 << n) - 1
    return x, z ^ ((x << 1) & mask) ^ (x >> 1)


# --- The variance ---

class ExactVariance:
    """Var[d_m C(0)] over the weighted MUB ensemble of H, for any Pauli generator.

    H is a PennyLane Hamiltonian, or its terms {(x, z): c_P} directly.
    """

    def __init__(self, H: Union[qml.Hamiltonian, Dict[Pauli, float]], n: int):
        self.n = n
        self.terms = H if isinstance(H, dict) else hamiltonian_terms(H, n)
        self.basis = FastPauliToBasis(n)
        norm = sum(abs(c) for c in self.terms.values())
        self.weights: Dict[Basis, float] = {}
        for p, c in self.terms.items():
            j = self.basis(p)
            self.weights[j] = self.weights.get(j, 0.0) + abs(c) / norm

    def __call__(self, generator: Pauli) -> float:
        gx, gz = generator
        total = 0.0
        for (x, z), c in self.terms.items():
            if _parity(gx & z) ^ _parity(gz & x):  # anti-commutes with the generator
                total += self.weights.get(self.basis((gx ^ x, gz ^ z)), 0.0) * c * c
        return total

    def theta1(self) -> float:
        """First parameter of the RyRz + CZ ansatz: Ry on qubit 0, first layer (V = Y_0)."""
        return self((1, 1))

    def ansatz_variances(self) -> Dict[str, list]:
        """Per-qubit variances for the RyRz + CZ ansatz with an even number of CZ chains.

        At theta = 0 only the parity of the number of CZ chains before a rotation matters.
        Rz is unchanged by the chain, while Y_i becomes Z_{i-1} Y_i Z_{i+1} in odd layers.
        """
        n = self.n
        ys = [(1 << q, 1 << q) for q in range(n)]
        return {
            "ry_even": [self(g) for g in ys],
            "ry_odd": [self(conjugate_by_cz_chain(g, n)) for g in ys],
            "rz": [self((0, 1 << q)) for q in range(n)],
        }

    def mean_over_parameters(self, layers: int) -> float:
        """Mean variance over all 2n(L+1) parameters, for even L (so that U(0) = I)."""
        if layers % 2:
            raise ValueError("Needs an even number of layers, so that U(0) = I")
        v = self.ansatz_variances()
        total = (
            (layers // 2 + 1) * sum(v["ry_even"])
            + (layers // 2) * sum(v["ry_odd"])
            + (layers + 1) * sum(v["rz"])
        )
        return total / (2 * self.n * (layers + 1))
