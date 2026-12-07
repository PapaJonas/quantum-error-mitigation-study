"""Evaluate every real-device run in results/real_device/ and rebuild the tables.

Picks up all real_device_*results_*.csv files (old and new runs) and treats
each job separately, because a device's calibration drifts between jobs.

For each job it compares, on the TEST seeds only (10 and 18):
  1. no correction,
  2. ML trained only on simulation (extended dataset; the device's own noise
     snapshot as profile when Qiskit ships one),
  3. ZNE linear and Richardson, when the run has folded copies (--zne),
  4. calibration on real circuits: a linear fit ideal ~ a * noisy + b learned
     on the job's non-test seeds (3 and 6 by default). Old runs have only test
     seeds; there it is fitted on one test seed and checked on the other.

Writes results/final/real_device_methods.csv and .png and
results/real_device/summary.md. notebooks/final_models.ipynb calls analyze().

Usage:
    uv run --group analysis experiments/analyze_real_device.py
    uv run --group analysis experiments/analyze_real_device.py --runs <dir>   # e.g. a dry-run folder
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: E402
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import LAYERS, QUBITS, SHOTS, SIMULATOR_SEED, make_circuit  # noqa: E402
from zne_baseline import FEATURES, TARGET, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "real_device"
FINAL = ROOT / "results" / "final"
EXTENDED = ROOT / "data" / "extended"
TEST_SEEDS = set(json.loads((ROOT / "data" / "manifest.json").read_text())["split_seeds"]["test"])
METHOD_NAMES = {
    "raw": "без корекції",
    "sim": "лише симуляція",
    "zne_linear": "ZNE лінійна",
    "zne_richardson": "ZNE Річардсон",
    "calibration": "калібрування на реальних схемах",
}
COLORS = {"raw": "#b0b0b0", "sim": "#7fa7d8", "zne_linear": "#e69f00", "zne_richardson": "#d55e00",
          "calibration": "#2f6db5"}


def default_model():
    return make_pipeline(XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.8,
                                      colsample_bytree=0.8, random_state=42))


def simulate_profile(fake_name, seeds):
    """Training rows for a device snapshot that the extended dataset does not have."""
    backend = FakeProviderForBackendV2().backend(fake_name)
    simulator = AerSimulator.from_backend(backend)
    pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=1,
                                                seed_transpiler=SIMULATOR_SEED)
    specs, circuits = [], []
    for qubits in QUBITS:
        for layers in LAYERS:
            for seed in seeds:
                circuit, features = make_circuit(qubits, layers, seed)
                ideal = float(Statevector.from_instruction(circuit).expectation_value(
                    SparsePauliOp("I" * (qubits - 1) + "Z")).real)
                measured = circuit.copy()
                measured.measure_all()
                specs.append((qubits, layers, seed, features, ideal))
                circuits.append(measured)
    result = simulator.run(pass_manager.run(circuits), shots=SHOTS, seed_simulator=SIMULATOR_SEED).result()
    rows = []
    for index, (qubits, layers, seed, features, ideal) in enumerate(specs):
        counts = result.get_counts(index)
        noisy = 1 - 2 * sum(c for bits, c in counts.items() if bits[-1] == "1") / SHOTS
        rows.append({"qubits": qubits, "layers": layers, "seed": seed, **features, "noise_profile": fake_name,
                     "ideal_z0": ideal, "noisy_z0": noisy, "delta": ideal - noisy, "split": "train"})
    return pd.DataFrame(rows)


def profile_for(backend, known):
    name = backend if backend.startswith("fake_") else "fake_" + backend.removeprefix("ibm_")
    if name in known:
        return name, "є в датасеті"
    try:
        FakeProviderForBackendV2().backend(name)
        return name, "просимульовано зараз"
    except Exception:  # noqa: BLE001
        return "unknown", "знімка немає, профіль невідомий"


def load_runs(folder):
    files = sorted(Path(folder).glob("real_device_*results_*.csv"))
    if not files:
        raise SystemExit(f"Немає файлів real_device_*results_*.csv у {folder}")
    frames = [pd.read_csv(path).assign(source_file=path.name) for path in files]
    return pd.concat(frames, ignore_index=True)


def shot_floor(frame):
    sigma = np.sqrt(np.clip(1 - frame["noisy_z0"] ** 2, 0, 1) / frame["shots"])
    return float((sigma * np.sqrt(2 / np.pi)).mean())


def bootstrap_ci(errors, rng, n=5000):
    errors = np.asarray(errors)
    means = rng.choice(errors, (n, len(errors))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def calibration_errors(job):
    test = job[job["seed"].isin(TEST_SEEDS)]
    calib = job[~job["seed"].isin(TEST_SEEDS)]
    if len(calib):
        fit = LinearRegression().fit(calib[["noisy_z0"]], calib["ideal_z0"])
        return (test["ideal_z0"] - fit.predict(test[["noisy_z0"]])).abs(), f"схем: {len(calib)}, seed {sorted(set(calib['seed']))}"
    parts = []
    seeds = sorted(set(test["seed"]))
    for held in seeds:
        fit_rows, eval_rows = test[test["seed"] != held], test[test["seed"] == held]
        fit = LinearRegression().fit(fit_rows[["noisy_z0"]], fit_rows["ideal_z0"])
        parts.append((eval_rows["ideal_z0"] - fit.predict(eval_rows[["noisy_z0"]])).abs())
    return pd.concat(parts).loc[test.index], f"перехресно між тестовими seed {seeds}"


def analyze(make_model=default_model, runs=RUNS, out=FINAL, summary_md=RUNS / "summary.md", verbose=True):
    runs = load_runs(runs)
    data = pd.read_csv(EXTENDED / "extended_expectations.csv")
    train = data[data["split"] == "train"]
    train_seeds = sorted(set(train["seed"]))
    known = set(data["noise_profile"])

    profiles, extra = {}, []
    for backend in sorted(set(runs["backend"])):
        profile, note = profile_for(backend, known)
        profiles[backend] = (profile, note)
        if note == "просимульовано зараз":
            if verbose:
                print(f"{backend}: симулюємо навчальні схеми зі знімком {profile}...", flush=True)
            extra.append(simulate_profile(profile, train_seeds))
    model = make_model().fit(pd.concat([train, *extra])[FEATURES], pd.concat([train, *extra])[TARGET])

    rng = np.random.default_rng(0)
    rows = []
    for (backend, job_id), job in runs.groupby(["backend", "job_id"], sort=False):
        profile, note = profiles[backend]
        job = job.copy()
        job["noise_profile"] = profile
        test = job[job["seed"].isin(TEST_SEEDS)]
        errors = {"raw": test["delta"].abs(),
                  "sim": (test["delta"] - model.predict(test[FEATURES])).abs()}
        if "zne_linear" in test and test["zne_linear"].notna().all():
            errors["zne_linear"] = (test["zne_linear"] - test["ideal_z0"]).abs()
            errors["zne_richardson"] = (test["zne_richardson"] - test["ideal_z0"]).abs()
        errors["calibration"], calib_note = calibration_errors(job)
        corr = float(test["ideal_z0"].corr(test["noisy_z0"]))
        for key, err in errors.items():
            low, high = bootstrap_ci(err, rng)
            rows.append({
                "backend": backend, "job_id": job_id, "calibration_time": job["calibration_time"].iloc[0],
                "method_key": key, "method": METHOD_NAMES[key], "n_test": len(err), "MAE": err.mean(),
                "CI95 low": low, "CI95 high": high, "vs raw": err.mean() / errors["raw"].mean() - 1,
                "better on": "" if key == "raw" else f"{int((err < errors['raw']).sum())}/{len(err)}",
                "shot_noise_floor": shot_floor(test), "corr_ideal_noisy": corr,
                "sim_profile": f"{profile} ({note})", "calibration_from": calib_note,
            })
    table = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out) / "real_device_methods.csv", index=False)
    plot(table, Path(out) / "real_device_methods.png")
    write_summary(table, summary_md)
    if verbose:
        print(table[["backend", "job_id", "method", "n_test", "MAE", "vs raw", "better on"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return table


def plot(table, path):
    jobs = list(table.groupby(["backend", "job_id"], sort=False))
    fig, axes = plt.subplots(1, len(jobs), figsize=(6.5 * len(jobs), 4.8), squeeze=False)
    for ax, ((backend, job_id), part) in zip(axes[0], jobs):
        x = np.arange(len(part))
        ax.bar(x, part["MAE"], color=[COLORS[k] for k in part["method_key"]],
               yerr=[part["MAE"] - part["CI95 low"], part["CI95 high"] - part["MAE"]], capsize=4)
        ax.axhline(part["shot_noise_floor"].iloc[0], color="black", linestyle="--", linewidth=1,
                   label="межа shot noise")
        ax.set_xticks(x, [m.replace(" на ", "\nна ") for m in part["method"]], rotation=25, ha="right", fontsize=9)
        for i, (mae, change, key) in enumerate(zip(part["MAE"], part["vs raw"], part["method_key"])):
            label = f"{mae:.3f}" if key == "raw" else f"{mae:.3f}\n{change:+.0%}"
            ax.text(i, mae * 0.5, label, ha="center", color="white", fontsize=9, fontweight="bold")
        ax.set_title(f"{backend}, {part['n_test'].iloc[0]} тестових схем\njob {job_id}", fontsize=10)
        ax.set_ylabel("MAE")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(table, path):
    lines = ["# Реальні пристрої: підсумок", "",
             "Згенеровано `experiments/analyze_real_device.py`. MAE на тестових seed (10 і 18), "
             "у дужках 95% довірчий інтервал (bootstrap).", ""]
    for (backend, job_id), part in table.groupby(["backend", "job_id"], sort=False):
        first = part.iloc[0]
        lines += [f"## `{backend}`, job `{job_id}`", "",
                  f"Калібрування пристрою: {first['calibration_time']}. Кореляція ideal і noisy: "
                  f"{first['corr_ideal_noisy']:.2f}. Профіль симуляції: {first['sim_profile']}. "
                  f"Калібрування на реальних схемах: {first['calibration_from']}. "
                  f"Межа shot noise: {first['shot_noise_floor']:.3f}.", "",
                  "| Метод | MAE | Зміна | Краще на |", "| --- | ---: | ---: | ---: |"]
        for _, row in part.iterrows():
            change = "" if row["method_key"] == "raw" else f"{row['vs raw']:+.0%}"
            lines.append(f"| {row['method']} | {row['MAE']:.4f} ({row['CI95 low']:.3f}..{row['CI95 high']:.3f}) "
                         f"| {change} | {row['better on']} |")
        lines.append("")
    Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS, help="folder with real_device_*results_*.csv")
    parser.add_argument("--out", type=Path, default=FINAL, help="folder for the table and the figure")
    args = parser.parse_args()
    summary = args.runs / "summary.md"
    analyze(runs=args.runs, out=args.out, summary_md=summary)
    print(f"\nТаблиця: {args.out / 'real_device_methods.csv'}\nГрафік: {args.out / 'real_device_methods.png'}\n"
          f"Підсумок: {summary}")


if __name__ == "__main__":
    main()
