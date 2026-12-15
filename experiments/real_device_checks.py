"""Extra checks behind the hardware conclusions, and the summary figure.

1. Which model fits real data best? Cross-validation grouped by seed, only on the
   240 calibration circuits (seeds 100 to 119) of the large ibm_kingston job. The
   test circuits are not used here. Writes results/final/real_model_cv.csv.
2. How different are the physical qubits on IQM and Rigetti? Mean error of every
   qubit. Writes results/final/qubit_errors.csv.
3. ML against ZNE in simulation and on ibm_kingston, one figure for the poster.
   Writes results/final/ml_vs_zne.png.

Usage (after analyze_real_device.py):
    uv run --group analysis experiments/real_device_checks.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_real_device as a  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openquantum_validation import exact_z, make_circuit, measured_values  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

LARGE_JOB = "dcgor05q9bcs73a9klgg"
ZNE_JOB = "dcgp6co51mas73dhtkp0"


def linear(columns):
    def predict(fit, held):
        return LinearRegression().fit(columns(fit), fit["ideal_z0"]).predict(columns(held))
    return predict


def line_per_size(fit, held):
    out = pd.Series(0.0, index=held.index)
    for qubits, part in held.groupby("qubits"):
        out[part.index] = linear(lambda d: d[["noisy_z0"]])(fit[fit["qubits"] == qubits], part)
    return out


def model_cv():
    runs = a.load_runs(a.RUNS)
    job = runs[(runs["job_id"] == LARGE_JOB) & ~a.is_test(runs["seed"])].reset_index(drop=True)
    data = pd.read_csv(a.EXTENDED / "extended_expectations.csv")
    train = data[data["split"] == "train"]
    job["noise_profile"] = "fake_kingston"
    job["sim"] = job["noisy_z0"] + a.default_model().fit(train[a.FEATURES], train[a.TARGET]).predict(job[a.FEATURES])

    def xgb_sim_and_real(fit, held):
        rows = pd.concat([train, fit.assign(noise_profile="real")])
        model = a.default_model().fit(rows[a.FEATURES], rows[a.TARGET])
        return held["noisy_z0"] + model.predict(held.assign(noise_profile="real")[a.FEATURES])

    def xgb_real(fit, held):
        columns = ["noisy_z0", "qubits", "layers", "circuit_depth"]
        model = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=42)
        return held["noisy_z0"] + model.fit(fit[columns], fit["delta"]).predict(held[columns])

    def with_depth(d):
        return np.c_[d["noisy_z0"], d["noisy_z0"] * d["circuit_depth"], d["noisy_z0"] * d["qubits"],
                     d["qubits"], d["circuit_depth"]]

    options = {
        "без корекції": lambda fit, held: held["noisy_z0"],
        "XGBoost, лише симуляція": lambda fit, held: held["sim"],
        "лінійна модель (наш вибір)": linear(lambda d: d[["noisy_z0"]]),
        "окрема лінія для кожного розміру": line_per_size,
        "лінійна + глибина і розмір": linear(with_depth),
        "лінійна поверх XGBoost із симуляції": linear(lambda d: d[["noisy_z0", "sim"]]),
        "XGBoost, симуляція + реальні схеми": xgb_sim_and_real,
        "XGBoost, лише реальні схеми": xgb_real,
    }
    rows = []
    for name, predict in options.items():
        errors = []
        for fit, held in GroupKFold(10).split(job, groups=job["seed"]):
            errors.extend(np.abs(job["ideal_z0"].iloc[held] - np.asarray(predict(job.iloc[fit], job.iloc[held]))))
        rows.append({"model": name, "n_circuits": len(job), "cv_MAE": np.mean(errors)})
    line = LinearRegression().fit(job[["noisy_z0"]], job["ideal_z0"])
    print(f"Поправка на ibm_kingston: ideal = {line.coef_[0]:.3f} * noisy {line.intercept_:+.3f}")
    return pd.DataFrame(rows)


def qubit_errors():
    rows = []
    for path in sorted(a.RUNS.glob("openquantum_run_*.json")):
        state = json.loads(path.read_text())
        counts = json.loads((path.parent / path.name.replace("openquantum_run_", "counts_")).read_text())
        calibration = json.loads((path.parent / path.name.replace("openquantum_run_", "calibration_")).read_text())
        _, measured, _ = measured_values(state, counts)
        errors = {}
        for task in state["tasks"]:
            if task["scale"] != 1:
                continue
            for member in task["members"]:
                key = (member["qubits"], member["layers"], member["seed"])
                for q, (ideal, noisy) in enumerate(zip(exact_z(make_circuit(*key)[0]), measured[(*key, 1)])):
                    errors.setdefault(member["path"][q], []).append((abs(ideal - noisy), noisy))
        for physical, values in sorted(errors.items()):
            error, noisy = np.array(values).T
            rows.append({"backend": state["label"], "physical_qubit": physical, "n_circuits": len(values),
                         "MAE": error.mean(), "min_abs_Z": np.abs(noisy).min(),
                         "readout_fidelity_from_calibration":
                             calibration["qubits"][f"${physical}"]["readout"]["fidelity"]["value"]})
    table = pd.DataFrame(rows)
    # stuck: every circuit gives almost the same extreme answer, whatever the circuit is
    table["stuck"] = (table["min_abs_Z"] > 0.85) & (table["MAE"] > 0.5)
    return table


def figure(path):
    sim = pd.read_csv(a.ROOT / "results" / "zne" / "summary_extended.csv").set_index("noise_profile").loc["overall"]
    real = pd.read_csv(a.FINAL / "real_device_methods.csv")
    real = real[real["job_id"] == ZNE_JOB].set_index("method_key")["MAE"]
    panels = [("Симуляція, 1 140 тестових прикладів",
               [sim["mae_raw"], sim["mae_zne_linear"], sim["mae_zne_richardson"], sim["mae_ml"]]),
              ("Реальний IBM Kingston, 288 тестових схем",
               [real["raw"], real["zne_linear"], real["zne_richardson"], real["calibration"]])]
    labels = ["без корекції\n1 запуск", "ZNE лінійна\n3 запуски", "ZNE Річардсон\n3 запуски", "ML (наша)\n1 запуск"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (title, values) in zip(axes, panels):
        ax.bar(labels, values, color=["#B0B0B0", "#E69F00", "#E9BE62", "#2F6DB5"], width=0.68)
        for i, value in enumerate(values):
            change = "" if i == 0 else f"\n{value / values[0] - 1:+.0%}".replace("-", "−")
            ax.text(i, value + max(values) * 0.015, f"{value:.4f}{change}", ha="center", fontsize=13, fontweight="bold")
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
        ax.set_ylabel("середня похибка (MAE), менше краще", fontsize=12)
        ax.tick_params(axis="x", labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    cv = model_cv()
    cv.to_csv(a.FINAL / "real_model_cv.csv", index=False)
    print(cv.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    qubits = qubit_errors()
    qubits.to_csv(a.FINAL / "qubit_errors.csv", index=False)
    for backend, part in qubits.groupby("backend"):
        worst = part.loc[part["MAE"].idxmax()]
        print(f"{backend}: кубітів {len(part)}, медіана похибки {part['MAE'].median():.3f}, найгірший "
              f"{int(worst['physical_qubit'])} ({worst['MAE']:.3f}), завжди одне значення: {part['stuck'].sum()}")
    figure(a.FINAL / "ml_vs_zne.png")


if __name__ == "__main__":
    main()
