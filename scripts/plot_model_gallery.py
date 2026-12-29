"""Exact gradient variance of the RyRz + CZ ansatz for eight spin models (no simulation).

    python scripts/plot_model_gallery.py
    python scripts/plot_model_gallery.py --slides   # large labels, from the saved json

Writes outputs/model_gallery.json and outputs/model_gallery.pdf. Variances are averaged over
the qubits, separately for the three kinds of generator: Y_i, Z_{i-1} Y_i Z_{i+1} (Ry behind
an odd number of CZ chains) and Z_i.
"""

import json
import random
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.exact_variance import ExactVariance

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def model(n, bonds, two_body, field=None):
    """Terms {(x, z): c} of sum_bonds w * (two-body terms) + sum_i (field terms)."""
    terms = {}

    def add(ops, c):  # ops: {qubit: letter}
        x = sum(1 << q for q, a in ops.items() if a in "XY")
        z = sum(1 << q for q, a in ops.items() if a in "ZY")
        terms[x, z] = terms.get((x, z), 0.0) + c

    for i, j, w in bonds:
        for ab, c in two_body.items():
            add({i: ab[0], j: ab[1]}, c * w)
    for a, c in (field or {}).items():
        for i in range(n):
            add({i: a}, c)
    return terms


def chain(n):
    return [(i, i + 1, 1.0) for i in range(n - 1)]


def square(n, diagonal=0.0):
    """Open L x L square lattice, n = L^2, with optional next-nearest-neighbour bonds."""
    L = round(n**0.5)
    at = lambda r, c: r * L + c
    bonds = [(at(r, c), at(r, c + 1), 1.0) for r in range(L) for c in range(L - 1)]
    bonds += [(at(r, c), at(r + 1, c), 1.0) for r in range(L - 1) for c in range(L)]
    if diagonal:
        bonds += [(at(r, c), at(r + 1, c + s), diagonal)
                  for r in range(L - 1) for c in range(L) for s in (1, -1) if 0 <= c + s < L]
    return bonds


def all_to_all(n, weight):
    return [(i, j, weight()) for i in range(n) for j in range(i + 1, n)]


def spin_glass(n):
    """Sherrington-Kirkpatrick couplings, one Gaussian instance per n (seed = n)."""
    rng = random.Random(n)
    return all_to_all(n, lambda: rng.gauss(0, 1) / n**0.5)


CHAIN_N = [4, 6, 8, 12, 16, 20, 30, 40, 50, 60, 70, 80, 90, 100]
SQUARE_N = [L * L for L in range(2, 11)]
ISING = {"ZZ": 1.0}
HEISENBERG = {"XX": 1.0, "YY": 1.0, "ZZ": 1.0}
DM = {"XX": 1.0, "YY": 0.5, "XY": 0.8, "YX": -0.8}

MODELS = [
    ("TFIM, chain", CHAIN_N, lambda n: model(n, chain(n), ISING, {"X": 1.0})),
    ("TFIM, 2D square", SQUARE_N, lambda n: model(n, square(n), ISING, {"X": 1.0})),
    ("Transverse-field spin glass (SK)", CHAIN_N, lambda n: model(n, spin_glass(n), ISING, {"X": 1.0})),
    ("DM, all-to-all", CHAIN_N, lambda n: model(n, all_to_all(n, lambda: 1 / n), DM, {"Z": 1.0})),
    ("Heisenberg, chain", CHAIN_N, lambda n: model(n, chain(n), HEISENBERG)),
    ("Heisenberg, chain + Z field", CHAIN_N, lambda n: model(n, chain(n), HEISENBERG, {"Z": 1.0})),
    ("Heisenberg J1-J2, 2D (J2 = 0.5)", SQUARE_N, lambda n: model(n, square(n, 0.5), HEISENBERG)),
    ("Ising + Z field (diagonal)", CHAIN_N, lambda n: model(n, chain(n), ISING, {"Z": 1.0})),
]
KINDS = [
    ("ry_even", "#0D47A1", "o", r"$R_Y$, generator $Y_i$"),
    ("ry_odd", "#1E88E5", "s", r"$R_Y$, generator $Z_{i-1}Y_iZ_{i+1}$"),
    ("rz", "#EF6C00", "^", r"$R_Z$, generator $Z_i$"),
]


def point(job):
    index, n = job
    v = ExactVariance(MODELS[index][2](n), n).ansatz_variances()
    return {"n": n, **{k: float(np.mean(v[k])) for k, *_ in KINDS}}


SLIDE_TITLES = ["TFIM, chain", "TFIM, 2D", "TFIM, spin glass", "DM, all-to-all",
                "Heisenberg, chain", "Heisenberg + $Z$ field", "$J_1$-$J_2$, 2D", "Ising + $Z$ (diagonal)"]


def plot_slides():
    """Same data as model_gallery.pdf, drawn for a projector: model_gallery_slides.pdf."""
    results = json.loads((OUTPUTS / "model_gallery.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 3.9), sharex=True, sharey=True)
    for ax, title, (name, *_) in zip(axes.flat, SLIDE_TITLES, MODELS):
        rows = results[name]
        zero = []
        for kind, color, marker, label in KINDS:
            y = [r[kind] for r in rows]
            ax.plot([r["n"] for r in rows], [v if v > 0 else np.nan for v in y],
                    color=color, marker=marker, ms=3.5, lw=1.6, label=label.replace(", generator", ":"),
                    # isolated nonzero values are accidental basis matches, not a trend: no line
                    ls="-" if all(y) else "none")
            if not any(y):
                zero.append((label.split(",")[0], color))
            elif not all(y):
                ax.text(0.95, 0.08, label.split(",")[0] + " = 0 at most $n$", color=color,
                        transform=ax.transAxes, ha="right", fontsize=11)
        if len(zero) == len(KINDS):
            ax.text(0.5, 0.5, "all exactly 0", color="#B22222", transform=ax.transAxes,
                    ha="center", va="center", fontsize=13, fontweight="bold")
        else:
            for text, color in zero:
                ax.text(0.95, 0.08, text + " = 0", color=color, transform=ax.transAxes, ha="right", fontsize=12)
        ax.set_yscale("log")
        ax.set_ylim(5e-7, 3)
        ax.set_yticks([1, 1e-2, 1e-4, 1e-6])
        ax.minorticks_off()
        ax.set_xlim(0, 106)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(labelsize=11)
        ax.set_title(title, fontsize=12, pad=4)
        ax.grid(True, alpha=0.3)
    fig.supylabel("Exact gradient variance", fontsize=12, x=0.012)
    handles, labels = axes[0, 3].get_legend_handles_labels()  # the panel where all three are lines
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=12, frameon=False,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.6, handletextpad=0.5)
    fig.text(0.985, 0.03, "$n$ qubits", ha="right", fontsize=12)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.6, w_pad=0.6)
    fig.savefig(OUTPUTS / "model_gallery_slides.pdf")


def main():
    jobs = [(i, n) for i, (_, ns, _) in enumerate(MODELS) for n in ns]
    order = sorted(jobs, key=lambda job: -job[1])  # largest first
    with Pool(min(4, cpu_count())) as pool:
        points = dict(zip(order, pool.map(point, order, chunksize=1)))
    results = {title: [points[i, n] for n in ns] for i, (title, ns, _) in enumerate(MODELS)}
    (OUTPUTS / "model_gallery.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), sharey=True)
    for ax, (title, rows) in zip(axes.flat, results.items()):
        for i, (kind, color, marker, label) in enumerate(KINDS):
            y = [r[kind] for r in rows]
            ax.plot([r["n"] for r in rows], [v if v > 0 else np.nan for v in y],
                    color=color, marker=marker, ms=4, lw=1.5, label=label)
            if not any(y):
                ax.text(0.97, 0.2 - 0.07 * i, label.split(",")[0] + (" (" + label.split("generator ")[1] + ")") + " = 0",
                        color=color, transform=ax.transAxes, ha="right", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(5e-7, 3)
        ax.set_xlim(0, 104)
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Number of qubits $n$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Exact gradient variance")
    handles, labels = axes[0, 3].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUTPUTS / "model_gallery.pdf")


if __name__ == "__main__":
    plot_slides() if "--slides" in sys.argv[1:] else main()
