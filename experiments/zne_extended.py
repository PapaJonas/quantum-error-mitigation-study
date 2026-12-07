"""ZNE vs ML on the large test split of the extended dataset (10 seeds, 1140 rows).

Same ZNE as experiments/zne_baseline.py (global folding 1, 3, 5; linear and
Richardson extrapolation), applied to every test row of
data/extended/extended_expectations.csv, including the fake_fez and
fake_kingston profiles. ML = XGBoost with the hyperparameters chosen on
validation in notebooks/final_models.ipynb, trained on the train split.

Usage:
    uv run --group analysis experiments/zne_extended.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from qiskit import transpile  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import QUBITS, LAYERS, SHOTS, SIMULATOR_SEED, make_circuit  # noqa: E402
from collect_extended import all_profiles  # noqa: E402
from zne_baseline import FEATURES, SCALES, TARGET, extrapolate, fold, make_pipeline, z0_from_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "extended"
OUTPUT = ROOT / "results" / "zne"


def main():
    data = pd.read_csv(DATA / "extended_expectations.csv")
    test_seeds = json.loads((DATA / "manifest.json").read_text())["split_seeds"]["test"]
    circuits = [(q, l, s, make_circuit(q, l, s)[0]) for q in QUBITS for l in LAYERS for s in test_seeds]

    rows = []
    for profile, simulator, capacity, pass_manager in all_profiles():
        selected = [item for item in circuits if item[0] <= capacity]
        folded = [fold(item[3], scale) for item in selected for scale in SCALES]
        if pass_manager is None:
            compiled = transpile(folded, simulator, optimization_level=0, seed_transpiler=SIMULATOR_SEED)
        else:
            compiled = pass_manager.run(folded)
        result = simulator.run(compiled, shots=SHOTS, seed_simulator=SIMULATOR_SEED + 7).result()
        for index, (qubits, layers, seed, _) in enumerate(selected):
            values = [z0_from_counts(result.get_counts(3 * index + j), SHOTS) for j in range(len(SCALES))]
            linear, richardson = extrapolate(values)
            rows.append({"circuit_id": f"q{qubits}_l{layers}_s{seed:02d}", "noise_profile": profile,
                         "zne_linear": linear, "zne_richardson": richardson})
        print(f"{profile}: {len(selected)} circuits", flush=True)
    zne = pd.DataFrame(rows)

    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]
    model = make_pipeline(XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.8,
                                       colsample_bytree=0.8, random_state=42))
    model.fit(train[FEATURES], train[TARGET])
    test = test.assign(ml_corrected=test["noisy_z0"] + model.predict(test[FEATURES]))
    merged = test.merge(zne, on=["circuit_id", "noise_profile"], how="inner")
    assert len(merged) == len(test) == 1140

    methods = {"raw": "noisy_z0", "zne_linear": "zne_linear", "zne_richardson": "zne_richardson",
               "ml": "ml_corrected"}

    def summarize(frame):
        return {f"mae_{name}": (frame[column] - frame["ideal_z0"]).abs().mean() for name, column in methods.items()}

    summary = [{"noise_profile": p, "rows": len(g), **summarize(g)} for p, g in merged.groupby("noise_profile")]
    summary.append({"noise_profile": "overall", "rows": len(merged), **summarize(merged)})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUTPUT / "summary_extended.csv", index=False, float_format="%.6f")
    merged[["circuit_id", "noise_profile", "ideal_z0", "noisy_z0", "zne_linear", "zne_richardson",
            "ml_corrected"]].to_csv(OUTPUT / "zne_extended_results.csv", index=False, float_format="%.10f")

    order = summary.sort_values("mae_raw")
    order = pd.concat([order[order["noise_profile"] != "overall"], order[order["noise_profile"] == "overall"]])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for k, (key, label, color) in enumerate((("raw", "без корекції", "#b0b0b0"),
                                             ("zne_linear", "ZNE лінійна (3 запуски)", "#e69f00"),
                                             ("zne_richardson", "ZNE Річардсон (3 запуски)", "#d55e00"),
                                             ("ml", "ML, XGBoost (1 запуск)", "#2f6db5"))):
        ax.bar(x + (k - 1.5) * 0.2, order[f"mae_{key}"], 0.2, label=label, color=color)
    labels = [p.replace("_", "\n", 1) if p != "overall" else "УСІ" for p in order["noise_profile"]]
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("MAE на test")
    ax.set_title("ML проти ZNE: 1 140 тестових прикладів, 10 профілів шуму")
    ax.legend(ncol=4, loc="upper left", frameon=False)
    ax.axvline(len(order) - 1.5, color="black", linewidth=0.8, linestyle=":")
    fig.tight_layout()
    fig.savefig(OUTPUT / "mae_by_method_extended.png", dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
