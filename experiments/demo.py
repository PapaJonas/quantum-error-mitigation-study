"""Live demo: one circuit, one noisy run, one ML correction.

Builds a circuit the model has never seen (a test seed by default), runs it on a
noisy simulator, corrects the result with the XGBoost model from
notebooks/final_models.ipynb, and compares both with the exact value.

Usage:
    uv run --group analysis experiments/demo.py
    uv run --group analysis experiments/demo.py --qubits 8 --layers 4 --seed 18 --noise depolarizing_high
    uv run --group analysis experiments/demo.py --noise fake_fez --all   # every test circuit
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from qiskit import transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import SHOTS  # noqa: E402
from collect_data import make_circuit  # noqa: E402
from collect_extended import all_profiles  # noqa: E402
from zne_baseline import FEATURES, TARGET, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "data" / "extended" / "extended_expectations.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubits", type=int, default=4, choices=(2, 4, 6, 8))
    parser.add_argument("--layers", type=int, default=8, choices=(2, 4, 8))
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--noise", default="fake_lagos")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--all", action="store_true", help="run every test circuit and print the summary")
    args = parser.parse_args()

    data = pd.read_csv(DATA)
    if args.seed in set(data.loc[data["split"] == "train", "seed"]):
        print(f"Увага: seed {args.seed} є в навчальних даних. Для чесного демо беріть тестовий seed.")
    train = data[data["split"] == "train"]
    model = make_pipeline(XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.8,
                                       colsample_bytree=0.8, random_state=42))
    model.fit(train[FEATURES], train[TARGET])

    profile = {name: (sim, cap, pm) for name, sim, cap, pm in all_profiles()}
    if args.noise not in profile:
        raise SystemExit(f"Невідомий шум. Варіанти: {', '.join(profile)}")
    simulator, capacity, pass_manager = profile[args.noise]

    def run(qubits, layers, seed):
        circuit, features = make_circuit(qubits, layers, seed)
        ideal = float(Statevector.from_instruction(circuit).expectation_value(
            SparsePauliOp("I" * (qubits - 1) + "Z")).real)
        measured = circuit.copy()
        measured.measure_all()
        compiled = pass_manager.run(measured) if pass_manager else transpile(measured, simulator, optimization_level=0)
        counts = simulator.run(compiled, shots=args.shots).result().get_counts()
        noisy = 1 - 2 * sum(c for bits, c in counts.items() if bits[-1] == "1") / args.shots
        row = pd.DataFrame([{**features, "noisy_z0": noisy, "qubits": qubits, "layers": layers,
                             "noise_profile": args.noise}])
        start = time.perf_counter()
        corrected = noisy + float(model.predict(row[FEATURES])[0])
        return ideal, noisy, corrected, (time.perf_counter() - start) * 1e3

    if args.all:
        test_seeds = sorted(set(data.loc[data["split"] == "test", "seed"]))
        specs = [(q, l, s) for q in (2, 4, 6, 8) if q <= capacity for l in (2, 4, 8) for s in test_seeds]
        results = pd.DataFrame([run(*spec) for spec in specs], columns=["ideal", "noisy", "corrected", "ms"])
        raw = (results["noisy"] - results["ideal"]).abs()
        fixed = (results["corrected"] - results["ideal"]).abs()
        print(f"\n{len(results)} нових схем, шум {args.noise}, {args.shots} shots")
        print(f"  середня похибка без корекції   {raw.mean():.4f}")
        print(f"  середня похибка після корекції {fixed.mean():.4f}   ({fixed.mean() / raw.mean() - 1:+.0%})")
        print(f"  корекція допомогла на          {(fixed < raw).mean():.0%} схем")
        return

    if args.qubits > capacity:
        raise SystemExit(f"{args.noise} має лише {capacity} кубітів.")
    ideal, noisy, corrected, elapsed_ms = run(args.qubits, args.layers, args.seed)
    print(f"\nСхема: кубітів {args.qubits}, шарів {args.layers}, seed {args.seed}, шум {args.noise}, shots {args.shots}")
    print(f"  точне значення <Z0>      {ideal:+.4f}")
    print(f"  шумний результат         {noisy:+.4f}   похибка {abs(noisy - ideal):.4f}")
    print(f"  після корекції моделлю   {corrected:+.4f}   похибка {abs(corrected - ideal):.4f}")
    print(f"  час роботи моделі        {elapsed_ms:.2f} мс")


if __name__ == "__main__":
    main()
