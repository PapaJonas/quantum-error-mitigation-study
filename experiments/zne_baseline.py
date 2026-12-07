"""Zero-noise extrapolation (ZNE) baseline on the held-out test split, compared with the
Random Forest correction from notebooks/eda_baseline_models.ipynb.

Test rows: seeds from data/manifest.json split_seeds.test, i.e. the 180 rows with
split == "test" in data/synthetic_expectations.csv.

Usage:
    uv run --group analysis experiments/zne_baseline.py
"""

import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import LAYERS, QUBITS, SHOTS, SIMULATOR_SEED, make_circuit, profiles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "results" / "zne"
SCALES = (1, 3, 5)
SHOTS_3X = 3 * SHOTS
NUM_FEATURES = ["noisy_z0", "qubits", "layers", "ry_abs_mean", "rz_abs_mean", "cx_count", "circuit_depth"]
CAT_FEATURES = ["noise_profile"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "delta"
SINGLE_REPEATS = 200
BATCH_REPEATS = 50

# Lagrange weights at x = 0 for the points x = 1, 3, 5 (quadratic Richardson).
RICHARDSON = np.array([15 / 8, -5 / 4, 3 / 8])


def fold(circuit, scale):
    """Global unitary folding: U (U^dag U)^k with barriers so nothing cancels."""
    folded = QuantumCircuit(circuit.num_qubits)
    folded.compose(circuit, inplace=True)
    inverse = circuit.inverse()
    for _ in range((scale - 1) // 2):
        folded.barrier()
        folded.compose(inverse, inplace=True)
        folded.barrier()
        folded.compose(circuit, inplace=True)
    folded.measure_all()
    return folded


def z0_from_counts(counts, shots):
    assert sum(counts.values()) == shots
    ones = sum(count for bits, count in counts.items() if bits[-1] == "1")
    return 1 - 2 * ones / shots


def gate_count(circuit):
    ops = circuit.count_ops()
    return sum(n for name, n in ops.items() if name not in ("barrier", "measure")), ops.get("cx", 0)


def extrapolate(values):
    values = np.asarray(values, dtype=float)
    intercept = np.polyfit(SCALES, values, 1)[1]
    linear = float(np.clip(intercept, -1, 1))
    richardson = float(np.clip(RICHARDSON @ values, -1, 1))
    return linear, richardson


def make_pipeline(model):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)],
                            remainder="passthrough")
    return Pipeline([("pre", pre), ("scale", StandardScaler(with_mean=False)), ("model", model)])


def test_circuits():
    manifest = json.loads((DATA / "manifest.json").read_text())
    seeds = manifest["split_seeds"]["test"]
    circuits = []
    for qubits in QUBITS:
        for layers in LAYERS:
            for seed in seeds:
                circuit, features = make_circuit(qubits, layers, seed)
                ideal = float(Statevector.from_instruction(circuit).expectation_value(
                    SparsePauliOp("I" * (qubits - 1) + "Z")).real)
                circuits.append({"circuit_id": f"q{qubits}_l{layers}_s{seed:02d}", "qubits": qubits,
                                 "layers": layers, "circuit": circuit, "ideal": ideal, **features})
    return circuits


def run_zne(circuits):
    rows, gates, timing = [], [], []
    for profile, simulator, capacity in profiles():
        selected = [(i, c) for i, c in enumerate(circuits) if c["qubits"] <= capacity]
        # Warm-up so one-time setup does not land in the timings.
        warm = transpile(fold(selected[0][1]["circuit"], 1), simulator, optimization_level=0,
                         seed_transpiler=SIMULATOR_SEED)
        simulator.run(warm, shots=SHOTS, seed_simulator=SIMULATOR_SEED).result()
        for index, item in selected:
            values, counts_total, t_transpile, t_run = {}, {}, {}, {}
            for j, scale in enumerate(SCALES):
                folded = fold(item["circuit"], scale)
                start = time.perf_counter()
                compiled = transpile(folded, simulator, optimization_level=0,
                                     seed_transpiler=SIMULATOR_SEED)
                t_transpile[scale] = time.perf_counter() - start
                counts_total[scale] = gate_count(compiled)
                start = time.perf_counter()
                result = simulator.run(compiled, shots=SHOTS,
                                       seed_simulator=SIMULATOR_SEED + 1000 * index + j).result()
                t_run[scale] = time.perf_counter() - start
                values[scale] = z0_from_counts(result.get_counts(), SHOTS)
            compiled = transpile(fold(item["circuit"], 1), simulator, optimization_level=0,
                                 seed_transpiler=SIMULATOR_SEED)
            result = simulator.run(compiled, shots=SHOTS_3X,
                                   seed_simulator=SIMULATOR_SEED + 1000 * index + 3).result()
            raw_3x = z0_from_counts(result.get_counts(), SHOTS_3X)
            linear, richardson = extrapolate([values[s] for s in SCALES])
            rows.append({
                "circuit_id": item["circuit_id"], "qubits": item["qubits"], "layers": item["layers"],
                "noise_profile": profile, "ideal_z0": item["ideal"],
                "zne_z0_scale1": values[1], "zne_z0_scale3": values[3], "zne_z0_scale5": values[5],
                "raw_3x_shots": raw_3x, "zne_linear": linear, "zne_richardson": richardson,
            })
            gates.append({
                "noise_profile": profile, "circuit_id": item["circuit_id"],
                **{f"gates_x{s}": counts_total[s][0] for s in SCALES},
                **{f"cx_x{s}": counts_total[s][1] for s in SCALES},
            })
            timing.append({
                "noise_profile": profile,
                **{f"transpile_x{s}": t_transpile[s] for s in SCALES},
                **{f"run_x{s}": t_run[s] for s in SCALES},
            })
    return pd.DataFrame(rows), pd.DataFrame(gates), pd.DataFrame(timing)


def noiseless_check(circuits):
    """With no noise, every scale factor must give the ideal value up to shot noise."""
    simulator = AerSimulator()
    rows = []
    for index, item in enumerate(circuits):
        for j, scale in enumerate(SCALES):
            folded = fold(item["circuit"], scale)
            exact = float(Statevector.from_instruction(folded.remove_final_measurements(inplace=False))
                          .expectation_value(SparsePauliOp("I" * (item["qubits"] - 1) + "Z")).real)
            compiled = transpile(folded, simulator, optimization_level=0, seed_transpiler=SIMULATOR_SEED)
            result = simulator.run(compiled, shots=SHOTS,
                                   seed_simulator=SIMULATOR_SEED + 1000 * index + j).result()
            value = z0_from_counts(result.get_counts(), SHOTS)
            rows.append({"circuit_id": item["circuit_id"], "scale": scale, "ideal_z0": item["ideal"],
                         "exact_folded_z0": exact, "sampled_z0": value,
                         "sigma": float(np.sqrt(max(1 - item["ideal"] ** 2, 1e-12) / SHOTS))})
    return pd.DataFrame(rows)


def ml_correction(test_rows):
    data = pd.read_csv(DATA / "synthetic_expectations.csv")
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]
    assert len(test) == len(test_rows) == 180
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42),
        "Small MLP": MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=42,
                                  early_stopping=True),
    }
    fitted, fit_seconds = {}, {}
    for name, model in models.items():
        pipe = make_pipeline(model)
        start = time.perf_counter()
        pipe.fit(train[FEATURES], train[TARGET])
        fit_seconds[name] = time.perf_counter() - start
        fitted[name] = pipe
    return data, test, fitted, fit_seconds


def inference_timing(fitted, test):
    rows = []
    batch = test[FEATURES]
    singles = [test[FEATURES].iloc[[i]] for i in range(len(test))]
    for name, pipe in fitted.items():
        pipe.predict(batch)  # warm-up
        samples = []
        for repeat in range(SINGLE_REPEATS):
            row = singles[repeat % len(singles)]
            start = time.perf_counter()
            pipe.predict(row)
            samples.append(time.perf_counter() - start)
        batch_samples = []
        for _ in range(BATCH_REPEATS):
            start = time.perf_counter()
            pipe.predict(batch)
            batch_samples.append((time.perf_counter() - start) / len(batch))
        rows.append({"group": "ml_inference", "metric": f"{name}: single row predict",
                     "n": SINGLE_REPEATS, "median_ms": 1000 * statistics.median(samples),
                     "mean_ms": 1000 * statistics.fmean(samples)})
        rows.append({"group": "ml_inference", "metric": f"{name}: batch of {len(batch)}, per row",
                     "n": BATCH_REPEATS, "median_ms": 1000 * statistics.median(batch_samples),
                     "mean_ms": 1000 * statistics.fmean(batch_samples)})
    return rows


def metrics(frame, columns):
    out = {}
    for name, column in columns.items():
        error = frame[column] - frame["ideal_z0"]
        out[f"mae_{name}"] = error.abs().mean()
        out[f"rmse_{name}"] = float(np.sqrt((error ** 2).mean()))
    return out


def plot(summary, path):
    methods = [("raw", "Без виправлення (1024)"), ("raw_3x", "Без виправлення (3072)"),
               ("zne_linear", "ZNE лінійна"), ("zne_richardson", "ZNE Річардсон"),
               ("ml", "Random Forest")]
    colors = ["#9aa0a6", "#c9ccd0", "#e69f00", "#d55e00", "#0072b2"]
    labels = ["\n".join(p.rsplit("_", 1)) if p != "overall" else "усі\nпрофілі" for p in summary["noise_profile"]]
    x = np.arange(len(summary))
    width = 0.16
    fig, ax = plt.subplots(figsize=(15, 6))
    for k, ((key, label), color) in enumerate(zip(methods, colors)):
        ax.bar(x + (k - 2) * width, summary[f"mae_{key}"], width, label=label, color=color)
    ax.set_xticks(x, labels, fontsize=10)
    ax.set_ylabel("MAE відносно ideal_z0")
    ax.set_title("MAE на тестовому наборі (180 рядків) за профілем шуму", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    ax.axvline(len(summary) - 1.5, color="black", linewidth=0.8, linestyle=":")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    circuits = test_circuits()
    assert len(circuits) == 24

    results, gates, zne_timing = run_zne(circuits)
    assert len(results) == 180

    data, test, fitted, fit_seconds = ml_correction(results)
    # Same rows, same order guard: join on (circuit_id, noise_profile).
    merged = results.merge(test[["circuit_id", "noise_profile", "noisy_z0", "ideal_z0", "ry_abs_mean", "rz_abs_mean",
                                  "cx_count", "circuit_depth"]],
                           on=["circuit_id", "noise_profile"], suffixes=("", "_data"), how="inner")
    assert len(merged) == 180
    assert np.allclose(merged["ideal_z0"], merged["ideal_z0_data"], atol=1e-9)
    rf = fitted["Random Forest"]
    merged["ml_corrected"] = merged["noisy_z0"] + rf.predict(merged[FEATURES])
    out_cols = ["circuit_id", "qubits", "layers", "noise_profile", "ideal_z0", "noisy_z0",
                "zne_z0_scale1", "zne_z0_scale3", "zne_z0_scale5", "raw_3x_shots",
                "zne_linear", "zne_richardson", "ml_corrected"]
    final = merged[out_cols]
    final.to_csv(OUTPUT / "zne_test_results.csv", index=False, float_format="%.10f")

    columns = {"raw": "noisy_z0", "raw_3x": "raw_3x_shots", "zne_linear": "zne_linear",
               "zne_richardson": "zne_richardson", "ml": "ml_corrected"}
    rows = []
    for profile, group in final.groupby("noise_profile", sort=True):
        rows.append({"noise_profile": profile, "rows": len(group), **metrics(group, columns)})
    rows.append({"noise_profile": "overall", "rows": len(final), **metrics(final, columns)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False, float_format="%.6f")
    plot(summary, OUTPUT / "mae_by_method.png")

    # Sanity checks.
    free = noiseless_check(circuits)
    free["z_sigma"] = (free["sampled_z0"] - free["ideal_z0"]).abs() / free["sigma"]
    sanity = [{"check": "noise-free exact folded Z0 equals ideal (max abs diff)",
               "value": float((free["exact_folded_z0"] - free["ideal_z0"]).abs().max())}]
    for scale, group in free.groupby("scale"):
        sanity.append({"check": f"noise-free sampled Z0 vs ideal, scale {scale}: mean abs diff",
                       "value": float((group["sampled_z0"] - group["ideal_z0"]).abs().mean())})
        sanity.append({"check": f"noise-free sampled Z0 vs ideal, scale {scale}: max abs diff in sigma",
                       "value": float(group["z_sigma"].max())})
    wide = free.pivot(index="circuit_id", columns="scale", values="sampled_z0")
    sanity.append({"check": "noise-free spread across scales (max-min), max over circuits",
                   "value": float((wide.max(axis=1) - wide.min(axis=1)).max())})
    gates["routed"] = gates["noise_profile"].str.startswith("fake_")
    for factor in (3, 5):
        for kind in ("gates", "cx"):
            gates[f"ratio_{kind}_x{factor}"] = gates[f"{kind}_x{factor}"] / gates[f"{kind}_x1"]
    for routed, group in gates.groupby("routed"):
        label = "fake backends (with SWAP routing)" if routed else "manual profiles (no routing)"
        for factor in (3, 5):
            for kind in ("gates", "cx"):
                ratio = group[f"ratio_{kind}_x{factor}"]
                if routed:
                    tolerance = 1.3 if kind == "cx" else 0.7  # routing SWAPs shift CX counts
                    assert ratio.between(factor - tolerance, factor + tolerance).all(), (kind, factor, ratio.min(), ratio.max())
                else:
                    assert np.allclose(ratio, factor), (kind, factor, ratio.min(), ratio.max())
                for stat in ("min", "median", "max"):
                    sanity.append({"check": f"{kind} count ratio x{factor} vs x1, {label}, {stat}",
                                   "value": float(getattr(ratio, stat)())})
    pd.DataFrame(sanity).to_csv(OUTPUT / "sanity_checks.csv", index=False, float_format="%.6f")

    # Timing.
    timing = inference_timing(fitted, test)
    for name, seconds in fit_seconds.items():
        timing.append({"group": "ml_training", "metric": f"{name}: fit on 1440 train rows (s, not ms)",
                       "n": 1, "median_ms": seconds, "mean_ms": seconds})
    zne_timing["run_3_circuits"] = zne_timing[["run_x1", "run_x3", "run_x5"]].sum(axis=1)
    zne_timing["transpile_3_circuits"] = zne_timing[["transpile_x1", "transpile_x3", "transpile_x5"]].sum(axis=1)
    scopes = [("all profiles", zne_timing)] + [(p, g) for p, g in zne_timing.groupby("noise_profile")]
    for scope, frame in scopes:
        for label, column in (("simulate 1 circuit (x1)", "run_x1"), ("simulate 3 folded circuits (x1+x3+x5)", "run_3_circuits"),
                              ("transpile 1 circuit (x1)", "transpile_x1"),
                              ("transpile 3 folded circuits", "transpile_3_circuits")):
            timing.append({"group": "zne_simulation", "metric": f"{scope}: {label}", "n": len(frame),
                           "median_ms": 1000 * float(frame[column].median()),
                           "mean_ms": 1000 * float(frame[column].mean())})
    pd.DataFrame(timing).to_csv(OUTPUT / "timing.csv", index=False, float_format="%.5f")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
    print(summary.round(4).to_string(index=False))
    print(pd.DataFrame(sanity).to_string(index=False))
    print(pd.DataFrame(timing).to_string(index=False))
    rf_only = merged["ml_corrected"] - merged["ideal_z0"]
    print(f"RF test MAE (reproduction check, expect ~0.0332): {rf_only.abs().mean():.4f}")
    for name, pipe in fitted.items():
        pred = pipe.predict(test[FEATURES])
        print(f"{name} test MAE on delta: {np.abs(pred - test[TARGET]).mean():.4f}")


if __name__ == "__main__":
    main()
