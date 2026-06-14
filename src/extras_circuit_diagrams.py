"""
Generate publication-quality PQFM circuit diagrams (PNG) for the paper.

Mirrors the EXACT circuit construction used in phase5_quantum_features.py
so the paper figures and the experiments are guaranteed identical.

Outputs (in --out-dir):
    pqfm_circuit_short.png      PQFM-Short (M=1, alpha=1.0)
    pqfm_circuit_long.png       PQFM-Long  (M=2, alpha=0.1)
    pqfm_circuit_compact_4q.png 4-qubit/3-feature schematic (paper Fig 1)


"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml


def make_pqfm(n_qubits, alpha, n_blocks, fiducial_angles):
    dev = qml.device("default.qubit", wires=n_qubits)

    def fiducial_state():
        for j in range(n_qubits):
            theta, phi = fiducial_angles[j]
            qml.RY(theta, wires=j)
            qml.RZ(phi, wires=j)

    def encode_block(x):
        idx = 0
        for p in range(0, n_qubits - 1, 2):
            jx, jy, jz = x[idx % len(x)], x[(idx+1) % len(x)], x[(idx+2) % len(x)]
            idx += 3
            qml.IsingXX(2 * alpha * jx / 4, wires=[p, p + 1])
            qml.IsingYY(2 * alpha * jy / 4, wires=[p, p + 1])
            qml.IsingZZ(2 * alpha * jz / 4, wires=[p, p + 1])
        for p in range(1, n_qubits - 1, 2):
            jx, jy, jz = x[idx % len(x)], x[(idx+1) % len(x)], x[(idx+2) % len(x)]
            idx += 3
            qml.IsingXX(2 * alpha * jx / 4, wires=[p, p + 1])
            qml.IsingYY(2 * alpha * jy / 4, wires=[p, p + 1])
            qml.IsingZZ(2 * alpha * jz / 4, wires=[p, p + 1])

    @qml.qnode(dev)
    def circuit(x):
        fiducial_state()
        for _ in range(n_blocks):
            encode_block(x)
        return [qml.expval(qml.PauliZ(j)) for j in range(n_qubits)]
    return circuit


def render_circuit_png(circuit, x, out_path, title):
    """Use qml.draw_mpl to produce a publication-quality figure."""
    fig, ax = qml.draw_mpl(circuit, decimals=2, style="default")(x)
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------ Full 16-qubit circuits ------
    N_FULL = 16
    P = 30  # number of features
    rng_short = np.random.default_rng(0)
    fid_short = [(rng_short.uniform(0, np.pi),
                  rng_short.uniform(0, 2 * np.pi)) for _ in range(N_FULL)]
    rng_long = np.random.default_rng(1)
    fid_long = [(rng_long.uniform(0, np.pi),
                 rng_long.uniform(0, 2 * np.pi)) for _ in range(N_FULL)]

    # Use a representative input: small random vector in [-2pi, 2pi]
    x_dummy = np.random.default_rng(42).uniform(-2*np.pi, 2*np.pi, P)

    print("Rendering full 16-qubit circuits...")
    c_short = make_pqfm(N_FULL, alpha=1.0, n_blocks=1, fiducial_angles=fid_short)
    render_circuit_png(c_short, x_dummy,
                       args.out_dir / "pqfm_circuit_short.png",
                       "PQFM-Short Circuit (16 qubits, M=1 block, $\\alpha$=1.0)")

    c_long = make_pqfm(N_FULL, alpha=0.1, n_blocks=2, fiducial_angles=fid_long)
    render_circuit_png(c_long, x_dummy,
                       args.out_dir / "pqfm_circuit_long.png",
                       "PQFM-Long Circuit (16 qubits, M=2 blocks, $\\alpha$=0.1)")

    # ------ Compact 4-qubit/3-feature schematic for the paper ------
    print("Rendering 4-qubit schematic for paper Figure 1...")
    rng_demo = np.random.default_rng(7)
    fid_demo = [(rng_demo.uniform(0, np.pi),
                 rng_demo.uniform(0, 2 * np.pi)) for _ in range(4)]
    c_demo = make_pqfm(4, alpha=1.0, n_blocks=1, fiducial_angles=fid_demo)
    x_demo = np.array([0.5, -0.3, 0.7])  # 3 features, simple values
    render_circuit_png(c_demo, x_demo,
                       args.out_dir / "pqfm_circuit_compact_4q.png",
                       "PQFM Schematic (4 qubits, 3 features) — Heisenberg Ansatz")

    print("\nAll circuit diagrams generated successfully.")


if __name__ == "__main__":
    main()
