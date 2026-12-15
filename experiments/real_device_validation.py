"""Run the benchmark circuits on a real IBM Quantum device (or a local fake one).

Default run = what we need for the final results, in one job:
  * test seeds 10 and 18 (the same 24 test circuits as before), and
  * validation seeds 3 and 6 (24 more circuits, used as real calibration
    examples, never as test),
  * each at noise scale 1, 3 and 5 (global folding) so ZNE can be compared
    with ML on hardware.
That is 48 circuits x 3 scales = 144 circuits, 1024 shots each.

The exact reference value is computed classically (Statevector). Seeds come
from data/manifest.json, so device rows stay comparable with the simulation.

Usage:
    uv run --group analysis experiments/ibm_setup.py                         # once, with the new key
    uv run --group analysis experiments/real_device_validation.py            # least busy device, asks before sending
    uv run --group analysis experiments/real_device_validation.py --backend ibm_fez --yes
    uv run --group analysis experiments/real_device_validation.py --backend fake_fez   # local dry run, no account
    uv run --group analysis experiments/analyze_real_device.py         # then recompute results

Output (in results/real_device/ unless --out is given):
    real_device_results_<backend>_<job_id>.csv   one row per circuit
    counts_<backend>_<job_id>.json               raw counts of every executed circuit
    manifest_<backend>_<job_id>.json             run settings and provenance
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import make_circuit  # noqa: E402
from zne_baseline import extrapolate, fold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "real_device"
QUBITS = (2, 4, 6, 8)
LAYERS = (2, 4, 8)
SPLITS = json.loads((ROOT / "data" / "manifest.json").read_text())["split_seeds"]
DEFAULT_SEEDS = SPLITS["test"] + SPLITS["validation"]  # [10, 18, 3, 6]
SHOTS = 1024  # the models are trained on 1024 shots; keep it


def get_backend(name, account=None):
    if name.startswith("fake_"):
        return FakeProviderForBackendV2().backend(name), True
    service = QiskitRuntimeService(name=account) if account else QiskitRuntimeService()
    if name == "auto":
        return service.least_busy(operational=True, simulator=False, min_num_qubits=max(QUBITS)), False
    return service.backend(name), False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="auto", help="ibm_<name>, fake_<name>, or auto (least busy)")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--no-zne", action="store_true", help="skip the folded copies (3x fewer circuits)")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--account", help="name of a saved account, if not the default one")
    parser.add_argument("--job", help="id of a job already sent with the same options: only fetch its results")
    parser.add_argument("--yes", action="store_true", help="do not ask before sending to hardware")
    args = parser.parse_args()
    scales = (1,) if args.no_zne else (1, 3, 5)

    backend, local = get_backend(args.backend, args.account)
    backend_name = backend.name
    properties = backend.properties()

    specs = [(qubits, layers, seed) for qubits in QUBITS for layers in LAYERS for seed in args.seeds]
    circuits, ideals, features_list = [], [], []
    for qubits, layers, seed in specs:
        circuit, features = make_circuit(qubits, layers, seed)
        observable = SparsePauliOp("I" * (qubits - 1) + "Z")
        ideals.append(float(Statevector.from_instruction(circuit).expectation_value(observable).real))
        features_list.append(features)
        circuits.extend(fold(circuit, scale) for scale in scales)

    split_of = {seed: split for split, seeds in SPLITS.items() for seed in seeds}
    print(f"Пристрій: {backend_name} ({backend.num_qubits} кубітів, {'локально' if local else 'IBM'})")
    print(f"Схем: {len(specs)} (seed {args.seeds}), масштаби шуму {list(scales)}, "
          f"разом {len(circuits)} запусків по {SHOTS} shots")
    if not local:
        print(f"Задач у черзі: {backend.status().pending_jobs}")
        if not args.yes and not args.job and input("Відправити на пристрій? [y/N] ").strip().lower() != "y":
            sys.exit("Скасовано.")

    pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuits = pass_manager.run(circuits)
    job = backend.service.job(args.job) if args.job else Sampler(mode=backend).run(isa_circuits, shots=SHOTS)
    job_id = job.job_id()
    print(f"job_id={job_id}, чекаємо результат...")
    result = job.result()
    finished = datetime.now(timezone.utc).isoformat(timespec="seconds")

    quantum_seconds = None
    try:
        quantum_seconds = job.usage()
    except Exception:  # noqa: BLE001
        pass

    rows, raw_counts = [], {}
    for index, (qubits, layers, seed) in enumerate(specs):
        circuit_id = f"q{qubits}_l{layers}_s{seed:02d}"
        values, ones = [], []
        for j, scale in enumerate(scales):
            counts = result[len(scales) * index + j].data.meas.get_counts()
            assert sum(counts.values()) == SHOTS
            raw_counts[f"{circuit_id}_x{scale}"] = counts
            # Qiskit shows logical qubit 0 at the right end of each bit string.
            ones.append(sum(count for bits, count in counts.items() if bits[-1] == "1"))
            values.append(1 - 2 * ones[-1] / SHOTS)
        ideal, noisy = ideals[index], values[0]
        zne = {}
        if len(scales) == 3:
            linear, richardson = extrapolate(values)
            zne = {"z0_scale3": values[1], "z0_scale5": values[2],
                   "zne_linear": linear, "zne_richardson": richardson}
        rows.append({
            "circuit_id": circuit_id, "qubits": qubits, "layers": layers, "seed": seed,
            "seed_split": split_of.get(seed, "other"),
            **features_list[index],
            "backend": backend_name,
            "backend_version": getattr(properties, "backend_version", None) if properties else None,
            "calibration_time": properties.last_update_date.isoformat() if properties else None,
            "job_id": job_id, "shots": SHOTS, "z0_ones": ones[0],
            "ideal_z0": ideal, "noisy_z0": noisy, "delta": ideal - noisy,
            **zne,
        })

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{backend_name}_{job_id}"
    csv_path = args.out / f"real_device_results_{stem}.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / f"counts_{stem}.json").write_text(json.dumps(raw_counts, sort_keys=True) + "\n")
    manifest = {
        "backend": backend_name, "local_fake_backend": local, "job_id": job_id,
        "finished_utc": finished, "quantum_seconds": quantum_seconds,
        "qubits": list(QUBITS), "layers": list(LAYERS), "seeds": list(args.seeds),
        "zne_scales": list(scales), "shots": SHOTS, "n_circuits": len(rows),
        "n_executions": len(circuits), "transpile_optimization_level": 1,
    }
    (args.out / f"manifest_{stem}.json").write_text(json.dumps(manifest, indent=2) + "\n")

    raw = sum(abs(row["delta"]) for row in rows) / len(rows)
    print(f"\nЗбережено {len(rows)} рядків: {csv_path}")
    print(f"MAE без корекції: {raw:.4f}. Кореляція з еталоном перевіряється в аналізі.")
    print("Далі: uv run --group analysis experiments/analyze_real_device.py")


if __name__ == "__main__":
    main()
