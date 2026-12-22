"""Exact gradient variance of the weighted MUB ensemble up to n = 100, against the simulations.

    python scripts/plot_exact_variance.py

Reads the simulated points from outputs/{tfim,dm}_ryrz{,_theta1}.json (they are not rerun).
Writes outputs/exact_variance.json, outputs/exact_variance.pdf and
outputs/exact_variance_wmub.pdf (weighted MUB only, linear axes, error bars).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exact_variance import ExactVariance
from src.hamiltonians import build_all_to_all_dm_hamiltonian, build_tfim_hamiltonian

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
QUBITS = list(range(2, 17)) + list(range(20, 101, 10))
LAYERS_FACTOR = 6  # L = 6n, as in src/experiments.py
MODELS = {
    "tfim": ("1D TFIM", build_tfim_hamiltonian),
    "dm": ("All-to-all DM model", build_all_to_all_dm_hamiltonian),
}


def compute() -> dict:
    results = {}
    for name, (_, build) in MODELS.items():
        rows = []
        for n in QUBITS:
            var = ExactVariance(build(n), n)
            rows.append({
                "n": n,
                "terms": len(var.terms),
                "sampled_bases": len(var.weights),
                "theta1": var.theta1(),
                "mean": var.mean_over_parameters(LAYERS_FACTOR * n),
            })
            print(name, rows[-1], flush=True)
        results[name] = rows
    return results


def plot(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (name, (title, _)) in zip(axes, MODELS.items()):
        rows = results[name]
        n = [r["n"] for r in rows]
        sim = {m: json.loads((OUTPUTS / f"{name}_ryrz{s}.json").read_text())
               for m, s in (("theta1", "_theta1"), ("mean", ""))}
        for metric, color, label in (
            ("theta1", "#0D47A1", r"$\partial_{\theta_1} C$"),
            ("mean", "#1E88E5", "mean over parameters"),
        ):
            ax.plot(n, [r[metric] for r in rows], color=color, lw=1.8, label=f"Weighted MUB, {label}: exact")
            ax.plot(sim[metric]["qubits"], sim[metric]["mub_var"], "o", color=color, ms=3.5,
                    label=f"Weighted MUB, {label}: simulated")
        ax.plot(sim["mean"]["qubits"], sim["mean"]["haar_var"], "s", color="#D81B60", ms=3.5,
                label="Random parameters, mean: simulated")
        ax.set_yscale("log")
        ax.set_ylim(6e-5, 1)
        ax.set_xlim(0, 102)
        ax.set_xticks([2, 16, 40, 60, 80, 100])
        ax.set_xlabel("Number of qubits $n$")
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Gradient variance at initialization")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "exact_variance.pdf")


def plot_wmub_only(results: dict) -> None:
    """Exact curve and simulated points with 95% error bars, without the random baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (name, (title, _)) in zip(axes, MODELS.items()):
        rows = results[name]
        for metric, suffix, color, label in (
            ("theta1", "_theta1", "#0D47A1", r"$\partial_{\theta_1} C$"),
            ("mean", "", "#EF6C00", "mean over parameters"),
        ):
            sim = json.loads((OUTPUTS / f"{name}_ryrz{suffix}.json").read_text())
            ax.plot([r["n"] for r in rows], [r[metric] for r in rows], color=color, lw=1.8, label=f"{label}: exact")
            ax.errorbar(sim["qubits"], sim["mub_var"], yerr=[1.96 * e for e in sim["mub_var_err"]],
                        fmt="o", color=color, ms=3, lw=0.8, capsize=1.5, label=f"{label}: simulated (95% CI)")
        ax.set_xlim(0, 102)
        ax.set_xticks([2, 16, 40, 60, 80, 100])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Number of qubits $n$")
        ax.set_title(f"{title}, weighted MUB ensemble", fontsize=11)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Gradient variance at initialization")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "exact_variance_wmub.pdf")


if __name__ == "__main__":
    results = compute()
    (OUTPUTS / "exact_variance.json").write_text(json.dumps(results, indent=2) + "\n")
    plot(results)
    plot_wmub_only(results)
