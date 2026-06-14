"""
Generate Projected Quantum Feature Map (PQFM) features for PSX events.

Implements the Heisenberg-ansatz PQFM, adapted for
PSX equity data and run on PennyLane's noiseless default.qubit simulator.

Two circuit variants:
    PQFM-Short: M=1 block, alpha=1.0  (shallower, larger rotations)
    PQFM-Long:  M=2 blocks, alpha=0.1 (deeper, smaller rotations)

Pipeline:
    1. Load classical features.
    2. Drop dead 'is_illiquid_day' col + raw label.
    3. Standardize, then squash via 2*pi*tanh(x/3) for rotation safety.
    4. Sample 5000 representative events (stratified by sector + label).
    5. Run PQFM-Short and PQFM-Long on the sample.
    6. Event matching: bin classical features into 4/10/30/60 bins,
       generate kappa identifiers, build lookup for the remaining ~100k
       events.
    7. Report coverage stats and write outputs.

Outputs (in --out-dir):
    psx_quantum_features_short.parquet   sampled events, PQFM-Short
    psx_quantum_features_long.parquet    sampled events, PQFM-Long
    psx_quantum_features_matched.parquet quantum features for ALL events
                                         after event matching (both variants)
    pqfm_circuit_short.txt               text drawing of PQFM-Short
    pqfm_circuit_long.txt                text drawing of PQFM-Long
    quantum_feature_distributions.csv    per-feature distribution stats
                                         (mirrors HSBC §4.1 Figure 9 data)
    quantum_features_log.txt             full run log


"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import pennylane as qml

# ---------------------------------------------------------------------------
# Config 
# ---------------------------------------------------------------------------
N_QUBITS = 16
SAMPLE_SIZE = 5000
SHOTS = None  # None = exact expectation values from statevector

CIRCUIT_VARIANTS = {
    "short": dict(M=1, alpha=1.0, seed=0),
    "long":  dict(M=2, alpha=0.1, seed=1),
}

EVENT_MATCH_BINS = [4, 10, 30, 60]


# ---------------------------------------------------------------------------
# Logging tee
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self._streams = streams
    def write(self, data):
        for s in self._streams:
            s.write(data); s.flush()
    def flush(self):
        for s in self._streams:
            s.flush()


def setup_logging(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_file


def banner(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# PQFM circuit: Heisenberg ansatz, inhomogeneous couplings
# ---------------------------------------------------------------------------
def make_pqfm_circuit(n_qubits, alpha, n_blocks, fiducial_angles):
    """Returns a callable QNode pqfm(x) -> list of 3N expectation values."""
    dev = qml.device("default.qubit", wires=n_qubits, shots=SHOTS)

    def fiducial_state():
        for j in range(n_qubits):
            theta, phi = fiducial_angles[j]
            qml.RY(theta, wires=j)
            qml.RZ(phi, wires=j)

    def encode_block(x):
        """One Heisenberg ansatz block: 2 Trotter steps (odd, then even).
        Distributes features across qubit pairs and the 3 Pauli axes."""
        n_pairs_odd = (n_qubits - 1 + 1) // 2  # pairs (0,1),(2,3),...
        n_pairs_even = (n_qubits - 1) // 2     # pairs (1,2),(3,4),...
        slots_per_step = (n_pairs_odd + n_pairs_even) * 3  # 3 axes

        idx = 0
        # Step 1: odd pairs (0,1), (2,3), ...
        for p in range(0, n_qubits - 1, 2):
            jx = x[idx % len(x)]; idx += 1
            jy = x[idx % len(x)]; idx += 1
            jz = x[idx % len(x)]; idx += 1
            qml.IsingXX(2 * alpha * jx / 4, wires=[p, p + 1])
            qml.IsingYY(2 * alpha * jy / 4, wires=[p, p + 1])
            qml.IsingZZ(2 * alpha * jz / 4, wires=[p, p + 1])
        # Step 2: even pairs (1,2), (3,4), ...
        for p in range(1, n_qubits - 1, 2):
            jx = x[idx % len(x)]; idx += 1
            jy = x[idx % len(x)]; idx += 1
            jz = x[idx % len(x)]; idx += 1
            qml.IsingXX(2 * alpha * jx / 4, wires=[p, p + 1])
            qml.IsingYY(2 * alpha * jy / 4, wires=[p, p + 1])
            qml.IsingZZ(2 * alpha * jz / 4, wires=[p, p + 1])

    @qml.qnode(dev, interface=None)
    def circuit(x):
        fiducial_state()
        for _ in range(n_blocks):
            encode_block(x)
        return (
            [qml.expval(qml.PauliX(j)) for j in range(n_qubits)] +
            [qml.expval(qml.PauliY(j)) for j in range(n_qubits)] +
            [qml.expval(qml.PauliZ(j)) for j in range(n_qubits)]
        )

    return circuit, dev


def draw_circuit(circuit, x_dummy, out_path):
    """Save a text drawing of the circuit for the paper."""
    try:
        text = qml.draw(circuit, max_length=200)(x_dummy)
        Path(out_path).write_text(text, encoding="utf-8")
        print(f"  Wrote: {out_path}")
    except Exception as e:
        print(f"  [WARN] could not draw circuit: {e}")


# ---------------------------------------------------------------------------
# Sampling & scaling
# ---------------------------------------------------------------------------
def stratified_sample(df, n, seed=42):
    """Sample n events stratified by (sector_id, y_next_dir)."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["_strat"] = df["sector_id"].astype(int) * 2 + df["y_next_dir"].astype(int)
    groups = df.groupby("_strat")
    weights = groups.size() / len(df)
    parts = []
    for k, w in weights.items():
        sub = groups.get_group(k)
        take = max(1, int(round(n * w)))
        take = min(take, len(sub))
        parts.append(sub.sample(n=take, random_state=int(rng.integers(1e9))))
    out = pd.concat(parts).sample(n=min(n, len(df)),
                                  random_state=int(rng.integers(1e9)))
    return out.drop(columns=["_strat"]).reset_index(drop=True)


def squash_features(X):
    """HSBC-style scaling: standardize, then 2*pi*tanh(x/3)."""
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    Xn = (X - mean) / std
    Xs = 2 * np.pi * np.tanh(Xn / 3)
    return Xs, (mean, std)


# ---------------------------------------------------------------------------
# Event matching
# ---------------------------------------------------------------------------
def make_kappa(X_squashed, n_bins):
    """Generate kappa identifier per row by binning each feature.

    X_squashed lives in roughly [-2pi, +2pi]; we bin in [-2pi, +2pi].
    Returns an ndarray of bytes-tuples (hashable).
    """
    edges = np.linspace(-2 * np.pi, 2 * np.pi, n_bins + 1)
    binned = np.clip(np.digitize(X_squashed, edges[1:-1]), 0, n_bins - 1)
    # Use a compact bytes representation for hashability + dict speed
    return [b.tobytes() for b in binned.astype(np.int8)]


def match_events(sample_kappa, sample_qfeat, full_kappa):
    """For each full-event kappa."""
    from collections import defaultdict
    bucket_sum = defaultdict(lambda: np.zeros(sample_qfeat.shape[1]))
    bucket_cnt = defaultdict(int)
    for k, q in zip(sample_kappa, sample_qfeat):
        bucket_sum[k] += q
        bucket_cnt[k] += 1
    bucket_mean = {k: v / bucket_cnt[k] for k, v in bucket_sum.items()}

    out = np.full((len(full_kappa), sample_qfeat.shape[1]), np.nan,
                  dtype=np.float64)
    matched = 0
    for i, k in enumerate(full_kappa):
        if k in bucket_mean:
            out[i] = bucket_mean[k]
            matched += 1
    return out, matched


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True,
                        help="psx_features.parquet from phase 3")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--variants", default="short,long",
                        help="Comma-separated subset of {short,long}")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(args.out_dir / "quantum_features_log.txt")

    try:
        banner("PSX Quantum Feature Generation -- Phase 5")
        print(f"  features: {args.features}")
        print(f"  out_dir:  {args.out_dir}")
        print(f"  qubits:   {N_QUBITS}")
        print(f"  sample:   {SAMPLE_SIZE} events")
        print(f"  variants: {args.variants}")

        variants = [v.strip() for v in args.variants.split(",")]
        for v in variants:
            if v not in CIRCUIT_VARIANTS:
                print(f"\n[FATAL] unknown variant {v}")
                return 2

        # Load
        if args.features.suffix == ".parquet":
            df = pd.read_parquet(args.features)
        else:
            df = pd.read_csv(args.features)
        df["Date"] = pd.to_datetime(df["Date"])

        # Drop dead and label-leaking cols
        for c in ["is_illiquid_day", "next_log_ret"]:
            if c in df.columns:
                df = df.drop(columns=[c])

        feat_cols = [c for c in df.columns
                     if c not in {"Date", "ticker", "y_next_dir"}]
        print(f"\n  Loaded: {len(df):,} rows, {len(feat_cols)} features")

        X_full = df[feat_cols].to_numpy(dtype=np.float64)
        X_squashed, (mu, sd) = squash_features(X_full)

        # Sample
        banner("Stratified sampling")
        sampled_df = stratified_sample(df, SAMPLE_SIZE)
        sample_idx = sampled_df.index.to_numpy()  # original index in df
        # rebuild integer positions (since stratified_sample reset_indexed)
        # we need the positional indices into df-as-loaded
        pos_lookup = {(d.value, t): i for i, (d, t) in
                      enumerate(zip(df["Date"], df["ticker"]))}
        sample_pos = np.array(
            [pos_lookup[(d.value, t)]
             for d, t in zip(sampled_df["Date"], sampled_df["ticker"])],
            dtype=np.int64,
        )
        X_sample = X_squashed[sample_pos]
        print(f"  Sample size: {len(X_sample)}")
        print(f"  Sample label balance: "
              f"{sampled_df['y_next_dir'].mean():.3f}")
        print(f"  Sample sector spread: "
              f"{sampled_df['sector_id'].nunique()} sectors covered")

        # ---- Quantum feature generation per variant ----
        all_qfeat_sample = {}
        for v in variants:
            cfg = CIRCUIT_VARIANTS[v]
            banner(f"Generating PQFM-{v.upper()}  "
                   f"(M={cfg['M']}, alpha={cfg['alpha']}, seed={cfg['seed']})")
            rng = np.random.default_rng(cfg["seed"])
            fiducial = [(rng.uniform(0, np.pi),
                         rng.uniform(0, 2 * np.pi))
                        for _ in range(N_QUBITS)]
            circuit, dev = make_pqfm_circuit(
                n_qubits=N_QUBITS,
                alpha=cfg["alpha"],
                n_blocks=cfg["M"],
                fiducial_angles=fiducial,
            )

            # Save circuit drawing
            draw_circuit(circuit, X_sample[0],
                         args.out_dir / f"pqfm_circuit_{v}.txt")

            # Checkpoint logic
            ckpt_path = args.out_dir / f"psx_quantum_features_{v}_partial.npz"
            if ckpt_path.exists():
                ck = np.load(ckpt_path)
                qf = ck["qf"]; done_n = int(ck["done"])
                print(f"  Resuming from row {done_n} / {len(X_sample)}")
            else:
                qf = np.zeros((len(X_sample), 3 * N_QUBITS), dtype=np.float64)
                done_n = 0

            t0 = time.time()
            for i in range(done_n, len(X_sample)):
                qf[i] = np.array(circuit(X_sample[i]))
                if (i + 1) % 250 == 0 or i == len(X_sample) - 1:
                    elapsed = time.time() - t0
                    rate = (i + 1 - done_n) / max(elapsed, 1e-9)
                    eta = (len(X_sample) - i - 1) / max(rate, 1e-9)
                    print(f"    row {i+1:>5}/{len(X_sample)}  "
                          f"rate={rate:.1f}/s  "
                          f"elapsed={elapsed/60:.1f}m  ETA={eta/60:.1f}m")
                    np.savez(ckpt_path, qf=qf, done=i + 1)
            np.savez(ckpt_path, qf=qf, done=len(X_sample))
            print(f"  Done in {(time.time()-t0)/60:.1f}m")
            all_qfeat_sample[v] = qf

        # ---- Distribution diagnostics ----
        banner("Quantum feature distributions")
        dist_rows = []
        for v in variants:
            qf = all_qfeat_sample[v]
            for i in range(qf.shape[1]):
                col = qf[:, i]
                qubit = i % N_QUBITS
                pauli = ["X", "Y", "Z"][i // N_QUBITS]
                dist_rows.append({
                    "variant": v,
                    "feature": f"{pauli}Q{qubit}",
                    "mean": col.mean(),
                    "std": col.std(),
                    "min": col.min(),
                    "max": col.max(),
                    "p25": np.percentile(col, 25),
                    "p50": np.percentile(col, 50),
                    "p75": np.percentile(col, 75),
                })
        dist_df = pd.DataFrame(dist_rows)
        dist_path = args.out_dir / "quantum_feature_distributions.csv"
        dist_df.to_csv(dist_path, index=False)
        print(f"  Wrote: {dist_path}")
        # Quick textual summary
        for v in variants:
            sub = dist_df[dist_df["variant"] == v]
            print(f"  PQFM-{v}: mean(|mean|)={sub['mean'].abs().mean():.4f}  "
                  f"mean(std)={sub['std'].mean():.4f}")

        # ---- Save sample-only quantum features ----
        banner("Saving per-variant sample quantum features")
        for v in variants:
            qf = all_qfeat_sample[v]
            qcols = ([f"q_{v}_X{j}" for j in range(N_QUBITS)] +
                     [f"q_{v}_Y{j}" for j in range(N_QUBITS)] +
                     [f"q_{v}_Z{j}" for j in range(N_QUBITS)])
            qdf = pd.DataFrame(qf, columns=qcols)
            qdf.insert(0, "ticker", sampled_df["ticker"].values)
            qdf.insert(0, "Date", sampled_df["Date"].values)
            out_path = args.out_dir / f"psx_quantum_features_{v}.parquet"
            try:
                qdf.to_parquet(out_path, index=False)
                print(f"  Wrote: {out_path}")
            except Exception as e:
                print(f"  Parquet failed ({e}); writing CSV.")
                qdf.to_csv(out_path.with_suffix(".csv"), index=False)

        # ---- Event matching ----
        banner("Classical-to-quantum event matching")
        match_results = {}
        for n_bins in EVENT_MATCH_BINS:
            sample_kappa = make_kappa(X_sample, n_bins)
            full_kappa = make_kappa(X_squashed, n_bins)
            unique_kappas = len(set(sample_kappa))
            full_unique = len(set(full_kappa))
            print(f"\n  n_bins={n_bins}  "
                  f"sample-unique-kappas={unique_kappas} / {len(X_sample)}  "
                  f"full-unique-kappas={full_unique} / {len(X_squashed)}")
            for v in variants:
                matched, n_matched = match_events(
                    sample_kappa, all_qfeat_sample[v], full_kappa
                )
                cov = n_matched / len(full_kappa)
                print(f"    PQFM-{v}: matched {n_matched:,}/{len(full_kappa):,}  "
                      f"({100*cov:.1f}% coverage)")
                match_results[(n_bins, v)] = (matched, cov)

        # Pick the best matching resolution per variant: highest coverage
        # with at least 90% (else best available)
        banner("Selecting matching resolution and writing matched dataset")
        chosen = {}
        for v in variants:
            best_bins, best_cov = None, -1
            for n_bins in EVENT_MATCH_BINS:
                _, cov = match_results[(n_bins, v)]
                # Prefer higher resolution at >=0.90 coverage
                if cov >= 0.90:
                    if best_bins is None or n_bins > best_bins:
                        best_bins, best_cov = n_bins, cov
            if best_bins is None:
                # Fallback: highest coverage
                best_bins = max(EVENT_MATCH_BINS,
                                key=lambda nb: match_results[(nb, v)][1])
                best_cov = match_results[(best_bins, v)][1]
            chosen[v] = best_bins
            print(f"  PQFM-{v}: chosen n_bins={best_bins} "
                  f"(coverage {100*best_cov:.1f}%)")

        # Build matched feature frame for ALL events
        out_frame = df[["Date", "ticker", "y_next_dir"]].copy()
        for v in variants:
            matched_arr, _ = match_results[(chosen[v], v)]
            qcols = ([f"q_{v}_X{j}" for j in range(N_QUBITS)] +
                     [f"q_{v}_Y{j}" for j in range(N_QUBITS)] +
                     [f"q_{v}_Z{j}" for j in range(N_QUBITS)])
            for i, c in enumerate(qcols):
                out_frame[c] = matched_arr[:, i]

        # Diagnostic: how many rows are fully matched in BOTH variants
        match_mask = out_frame[
            [c for c in out_frame.columns
             if c.startswith("q_")]
        ].notna().all(axis=1)
        print(f"\n  Rows with full quantum coverage (both variants): "
              f"{int(match_mask.sum()):,} / {len(out_frame):,}  "
              f"({100*match_mask.mean():.1f}%)")

        out_path = args.out_dir / "psx_quantum_features_matched.parquet"
        try:
            out_frame.to_parquet(out_path, index=False)
            print(f"  Wrote: {out_path}")
        except Exception as e:
            print(f"  Parquet failed ({e}); writing CSV.")
            out_frame.to_csv(out_path.with_suffix(".csv"), index=False)
        out_frame.to_csv(args.out_dir / "psx_quantum_features_matched.csv",
                         index=False)

        banner("Done")
        return 0

    finally:
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
