"""Evaluate every real-device run in results/real_device/ and rebuild the tables.

Picks up all real_device_*results_*.csv files (old and new runs) and treats
each job separately, because a device's calibration drifts between jobs.

For each job it compares, on the TEST seeds only (10 and 18, and 120 and above
for large runs):
  1. no correction,
  2. ML trained only on simulation (extended dataset; the device's own noise
     snapshot as profile when Qiskit ships one),
  3. ZNE linear and Richardson, when the run has folded copies (--zne),
  4. calibration on real circuits: a linear fit ideal ~ a * noisy + b learned
     on the job's non-test seeds (3 and 6 by default, 100 to 119 for large
     runs). A job with test seeds only uses the calibration circuits that the
     same device ran on the same day. Old runs have none; there the line is
     fitted on one test seed and checked on the other.

Runs with saved raw counts also give Z of every other qubit. Those values are
compared in a second table (no simulation model there: it is trained on qubit 0).

Writes results/final/real_device_methods.csv and .png, real_device_all_qubits.csv
and results/real_device/summary.md. notebooks/final_models.ipynb calls analyze().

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
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import LAYERS, QUBITS, SHOTS, SIMULATOR_SEED, make_circuit  # noqa: E402
from openquantum_validation import DEVICES, exact_z, measured_values, native  # noqa: E402
from zne_baseline import FEATURES, TARGET, extrapolate, fold, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "real_device"
FINAL = ROOT / "results" / "final"
EXTENDED = ROOT / "data" / "extended"
TEST_SEEDS = set(json.loads((ROOT / "data" / "manifest.json").read_text())["split_seeds"]["test"])
NEW_TEST_SEED = 120  # seeds 100 to 119 of a large run are for calibration, 120 and above for test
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


def noise_from_calibration(calibration, path, basis):
    """Gate and readout errors of the exact qubits a circuit ran on.

    Average gate fidelity F gives the depolarizing strength (1 - F) * d / (d - 1).
    """
    noise = NoiseModel(basis_gates=basis)
    pairs = {frozenset(gate["qubits"]): gate["fidelity"]["value"] for gate in calibration["gates"]
             if gate["name"] == "cz" and gate.get("fidelity")}
    one_qubit_gates = [name for name in basis if name not in ("rz", "cz")]  # rz is done in software, no error
    for index, physical in enumerate(path):
        qubit = calibration["qubits"][f"${physical}"]
        rb = {item["protocol"]: item["fidelity"]["value"] for item in qubit["benchmarks"]}
        fidelity = rb.get("simultaneous_rb", rb.get("rb"))
        noise.add_quantum_error(depolarizing_error((1 - fidelity) * 2, 1), one_qubit_gates, [index])
        readout = qubit["readout"]["fidelity"]["value"]
        matrix = qubit["readout"].get("confusion_matrix") or [[readout, 1 - readout], [1 - readout, readout]]
        noise.add_readout_error(ReadoutError(matrix), [index])
        if index + 1 < len(path):
            error = depolarizing_error((1 - pairs[frozenset((f"${physical}", f"${path[index + 1]}"))]) * 4 / 3, 2)
            noise.add_quantum_error(error, "cz", [index, index + 1])
            noise.add_quantum_error(error, "cz", [index + 1, index])
    return noise


def simulate_calibration(run, calibration, profile, seeds):
    """Training rows for an Open Quantum device: its own calibration, our own qubits."""
    basis, groups, rows = DEVICES[run["backend"]]["basis"], run["groups"], []
    for group_index, group in enumerate(groups):
        for qubits in QUBITS:
            noise = noise_from_calibration(calibration, group[str(qubits)], basis)
            simulator = AerSimulator(noise_model=noise)
            specs = [(layers, seed) for layers in LAYERS for seed in seeds if seed % len(groups) == group_index]
            made = [make_circuit(qubits, layers, seed) for layers, seed in specs]
            result = simulator.run([native(fold(circuit, 1), basis) for circuit, _ in made], shots=SHOTS,
                                   seed_simulator=SIMULATOR_SEED).result()
            for index, ((layers, seed), (circuit, features)) in enumerate(zip(specs, made)):
                ideal = float(Statevector.from_instruction(circuit).expectation_value(
                    SparsePauliOp("I" * (qubits - 1) + "Z")).real)
                ones = sum(c for bits, c in result.get_counts(index).items() if bits[-1] == "1")
                noisy = 1 - 2 * ones / SHOTS
                rows.append({"qubits": qubits, "layers": layers, "seed": seed, **features, "noise_profile": profile,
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


def is_test(seeds):
    return seeds.isin(TEST_SEEDS) | (seeds >= NEW_TEST_SEED)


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


def same_day(runs, job):
    """Calibration circuits from other jobs of the same device with the same calibration day."""
    day = runs["calibration_time"].str[:10] == job["calibration_time"].iloc[0][:10]
    return runs[(runs["backend"] == job["backend"].iloc[0]) & day & ~is_test(runs["seed"])]


def change_ci(errors, raw, n=5000):
    """95% interval of the relative change; both methods are resampled on the same circuits."""
    errors, raw = np.asarray(errors), np.asarray(raw)
    picks = np.random.default_rng(1).integers(len(raw), size=(n, len(raw)))
    return np.percentile(errors[picks].mean(axis=1) / raw[picks].mean(axis=1) - 1, [2.5, 97.5])


def calibration_errors(job, spare=None):
    test, calib = job[is_test(job["seed"])], job[~is_test(job["seed"])]
    if not len(calib) and spare is not None:
        calib = spare
    if len(calib):
        fit = LinearRegression().fit(calib[["noisy_z0"]], calib["ideal_z0"])
        return (test["ideal_z0"] - fit.predict(test[["noisy_z0"]])).abs(), f"схем: {len(calib)}, seed {', '.join(map(str, sorted(set(calib['seed']))))}"
    parts = []
    seeds = sorted(set(test["seed"]))
    for held in seeds:
        fit_rows, eval_rows = test[test["seed"] != held], test[test["seed"] == held]
        fit = LinearRegression().fit(fit_rows[["noisy_z0"]], fit_rows["ideal_z0"])
        parts.append((eval_rows["ideal_z0"] - fit.predict(eval_rows[["noisy_z0"]])).abs())
    return pd.concat(parts).loc[test.index], f"перехресно між тестовими seed {seeds}"


def ibm_values(counts):
    """Same output as measured_values, from the counts file of real_device_validation.py."""
    exact, measured = {}, {}
    for name, bits_counts in counts.items():
        key = tuple(int(part[1:]) for part in name.split("_"))  # q4_l2_s10_x1
        exact.setdefault(key[:3], exact_z(make_circuit(*key[:3])[0]))
        shots = sum(bits_counts.values())
        measured[key] = [1 - 2 * sum(n for bits, n in bits_counts.items() if bits[-1 - q] == "1") / shots
                         for q in range(key[0])]
    return exact, measured


def all_qubits(folder):
    """One row per (circuit, qubit) for every run that has raw counts."""
    rows = []
    for path in sorted(Path(folder).glob("counts_*.json")):
        counts = json.loads(path.read_text())
        state_path = path.parent / path.name.replace("counts_", "openquantum_run_")
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if len(counts) < len(state["tasks"]):
                continue  # this run is not finished yet
            exact, measured, _ = measured_values(state, counts)
            backend, job_id, day = state["label"], state["run_id"], state["calibration_time"]
        else:
            manifest = json.loads((path.parent / path.name.replace("counts_", "manifest_")).read_text())
            exact, measured = ibm_values(counts)
            backend, job_id = manifest["backend"], manifest["job_id"]
            day = manifest["finished_utc"]
        for (qubits, layers, seed), ideal in exact.items():
            by_scale = [measured.get((qubits, layers, seed, scale)) for scale in (1, 3, 5)]
            for q in range(qubits):
                row = {"backend": backend, "job_id": job_id, "calibration_time": day, "qubits": qubits, "layers": layers, "seed": seed,
                       "qubit": q, "ideal_z0": ideal[q], "noisy_z0": by_scale[0][q]}
                if all(by_scale):
                    row["zne_linear"], row["zne_richardson"] = extrapolate([z[q] for z in by_scale])
                rows.append(row)
    return pd.DataFrame(rows)


def analyze_all_qubits(folder):
    """Raw, ZNE and calibration on all qubits. Values of one circuit are related,
    so the confidence interval resamples whole circuits, not single values."""
    values = all_qubits(folder)
    if values.empty:
        return values
    rng, rows = np.random.default_rng(0), []
    for (backend, job_id), job in values.groupby(["backend", "job_id"], sort=False):
        test = job[is_test(job["seed"])]
        errors = {"raw": (test["ideal_z0"] - test["noisy_z0"]).abs()}
        if "zne_linear" in test and test["zne_linear"].notna().all():
            errors["zne_linear"] = (test["zne_linear"] - test["ideal_z0"]).abs()
            errors["zne_richardson"] = (test["zne_richardson"] - test["ideal_z0"]).abs()
        errors["calibration"], _ = calibration_errors(job, same_day(values, job))
        for key, err in errors.items():
            circuits = err.groupby([test["qubits"], test["layers"], test["seed"]]).agg(["sum", "count"]).to_numpy()
            picks = circuits[rng.integers(len(circuits), size=(5000, len(circuits)))].sum(axis=1)
            low, high = np.percentile(picks[:, 0] / picks[:, 1], [2.5, 97.5])
            rows.append({"backend": backend, "job_id": job_id, "method_key": key, "method": METHOD_NAMES[key],
                         "n_values": len(job), "n_test": len(err), "n_test_circuits": len(circuits),
                         "MAE": err.mean(), "CI95 low": low, "CI95 high": high,
                         "vs raw": err.mean() / errors["raw"].mean() - 1})
    return pd.DataFrame(rows)


def analyze(make_model=default_model, runs=RUNS, out=FINAL, summary_md=RUNS / "summary.md", verbose=True):
    folder, runs = runs, load_runs(runs)
    data = pd.read_csv(EXTENDED / "extended_expectations.csv")
    train = data[data["split"] == "train"]
    train_seeds = sorted(set(train["seed"]))
    known = set(data["noise_profile"])

    profiles, models = {}, {}
    for backend in sorted(set(runs["backend"])):
        extra = []
        run_file = next(iter(sorted(Path(folder).glob(f"openquantum_run_{backend}_*.json"), reverse=True)), None)
        if run_file:
            profile, note = f"cal_{backend}", "з файлу калібрування пристрою"
            calibration = json.loads((run_file.parent / run_file.name.replace("openquantum_run_", "calibration_")).read_text())
            extra.append(simulate_calibration(json.loads(run_file.read_text()), calibration, profile, train_seeds))
        else:
            profile, note = profile_for(backend, known)
            if note == "просимульовано зараз":
                if verbose:
                    print(f"{backend}: симулюємо навчальні схеми зі знімком {profile}...", flush=True)
                extra.append(simulate_profile(profile, train_seeds))
        profiles[backend] = (profile, note)
        rows = pd.concat([train, *extra])
        models[backend] = make_model().fit(rows[FEATURES], rows[TARGET])

    rng = np.random.default_rng(0)
    rows = []
    for (backend, job_id), job in runs.groupby(["backend", "job_id"], sort=False):
        profile, note = profiles[backend]
        job = job.copy()
        job["noise_profile"] = profile
        test = job[is_test(job["seed"])]
        errors = {"raw": test["delta"].abs(),
                  "sim": (test["delta"] - models[backend].predict(test[FEATURES])).abs()}
        if "zne_linear" in test and test["zne_linear"].notna().all():
            errors["zne_linear"] = (test["zne_linear"] - test["ideal_z0"]).abs()
            errors["zne_richardson"] = (test["zne_richardson"] - test["ideal_z0"]).abs()
        errors["calibration"], calib_note = calibration_errors(job, same_day(runs, job))
        corr = float(test["ideal_z0"].corr(test["noisy_z0"]))
        for key, err in errors.items():
            low, high = bootstrap_ci(err, rng)
            change_low, change_high = change_ci(err, errors["raw"])
            versus = ""
            if key == "calibration" and "zne_linear" in errors:
                zne = errors["zne_linear"]
                low_z, high_z = change_ci(err, zne)
                versus = f"{err.mean() / zne.mean() - 1:+.0%} ({low_z:+.0%}..{high_z:+.0%})"
            rows.append({
                "backend": backend, "job_id": job_id, "calibration_time": job["calibration_time"].iloc[0],
                "method_key": key, "method": METHOD_NAMES[key], "n_test": len(err), "MAE": err.mean(),
                "CI95 low": low, "CI95 high": high, "vs raw": err.mean() / errors["raw"].mean() - 1,
                "vs raw low": change_low, "vs raw high": change_high,
                "better on": "" if key == "raw" else f"{int((err < errors['raw']).sum())}/{len(err)}",
                "vs ZNE": versus, "shot_noise_floor": shot_floor(test), "corr_ideal_noisy": corr,
                "sim_profile": f"{profile} ({note})", "calibration_from": calib_note,
            })
    table = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out) / "real_device_methods.csv", index=False)
    plot(table, Path(out) / "real_device_methods.png")
    every = analyze_all_qubits(folder)
    if len(every):
        every.to_csv(Path(out) / "real_device_all_qubits.csv", index=False)
    write_summary(table, every, summary_md)
    if verbose:
        print(table[["backend", "job_id", "method", "n_test", "MAE", "vs raw", "better on"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return table


def plot(table, path):
    jobs = list(table.groupby(["backend", "job_id"], sort=False))
    columns = min(3, len(jobs))
    lines = -(-len(jobs) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(6 * columns, 4.8 * lines), squeeze=False)
    for ax in axes.flat[len(jobs):]:
        ax.axis("off")
    for ax, ((backend, job_id), part) in zip(axes.flat, jobs):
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


def write_summary(table, every, path):
    lines = ["# Реальні пристрої: підсумок", "",
             "Згенеровано `experiments/analyze_real_device.py`. MAE на тестових seed (10 і 18, "
             "у великих запусках від 120), у дужках 95% довірчий інтервал (bootstrap).", ""]
    for (backend, job_id), part in table.groupby(["backend", "job_id"], sort=False):
        first = part.iloc[0]
        lines += [f"## `{backend}`, job `{job_id}`", "",
                  f"Калібрування пристрою: {first['calibration_time']}. Кореляція ideal і noisy: "
                  f"{first['corr_ideal_noisy']:.2f}. Профіль симуляції: {first['sim_profile']}. "
                  f"Калібрування на реальних схемах: {first['calibration_from']}. "
                  f"Межа shot noise: {first['shot_noise_floor']:.3f}.", "",
                  "| Метод | MAE | Зміна | Краще на |", "| --- | ---: | ---: | ---: |"]
        for _, row in part.iterrows():
            change = "" if row["method_key"] == "raw" else (
                f"{row['vs raw']:+.0%} ({row['vs raw low']:+.0%}..{row['vs raw high']:+.0%})")
            lines.append(f"| {row['method']} | {row['MAE']:.4f} ({row['CI95 low']:.3f}..{row['CI95 high']:.3f}) "
                         f"| {change} | {row['better on']} |")
        versus = part["vs ZNE"].iloc[-1]
        if versus:
            lines += ["", f"Похибка калібрування проти лінійної ZNE на тих самих схемах: {versus}."]
        lines.append("")
    if len(every):
        lines += ["## Усі кубіти", "",
                  "Кожна схема вимірює всі свої кубіти, тому з тих самих запусків маємо Z кожного кубіта. "
                  "Значення з однієї схеми пов'язані, тому інтервал рахуємо по схемах.", "",
                  "| Пристрій | Значень | З них тест | Метод | MAE | Зміна |", "| --- | ---: | ---: | --- | ---: | ---: |"]
        for _, row in every.iterrows():
            change = "" if row["method_key"] == "raw" else f"{row['vs raw']:+.0%}"
            lines.append(f"| `{row['backend']}` | {row['n_values']} | {row['n_test']} | {row['method']} "
                         f"| {row['MAE']:.4f} ({row['CI95 low']:.3f}..{row['CI95 high']:.3f}) | {change} |")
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
