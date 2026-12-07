"""Run the full fixed test-seed circuit set on real IBM Quantum hardware and
compare against the exact Statevector ground truth.

Scope: every (qubits, layers, seed) combination already used as the held-out
test split of data/synthetic_expectations.csv (seeds 10 and 18, from
data/manifest.json split_seeds.test) -- 24 circuits total, directly
comparable to the simulated test-set evaluation already in
notebooks/eda_baseline_models.ipynb. This does not feed the training data --
it is a separate, explicitly labeled real-hardware check, per
data/README.md's "Пізніше: дані реального пристрою" protocol (test seeds
only, full run provenance recorded).

Usage:
    uv run experiments/real_device_validation.py --backend ibm_fez
    uv run experiments/real_device_validation.py --backend ibm_fez --zne --seeds 10 18 3 6
    uv run experiments/real_device_validation.py --backend fake_fez --zne   # local dry run

--zne adds folded copies of every circuit (noise scale 3 and 5, see
experiments/zne_baseline.py) so ZNE can be compared with ML on hardware.
--seeds lets you add more circuits (for example validation seeds 3 and 6 as
real calibration examples). A backend name starting with "fake_" runs
locally on the packaged snapshot, with no IBM account needed.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import make_circuit  # noqa: E402
from zne_baseline import extrapolate, fold  # noqa: E402


OUTPUT = Path(__file__).resolve().parents[1] / "results" / "real_device"
QUBITS = (2, 4, 6, 8)
LAYERS = (2, 4, 8)
TEST_SEEDS = (10, 18)  # from data/manifest.json split_seeds.test
SHOTS = 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="ibm_fez")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TEST_SEEDS))
    parser.add_argument("--zne", action="store_true")
    args = parser.parse_args()
    backend_name = args.backend
    scales = (1, 3, 5) if args.zne else (1,)

    if backend_name.startswith("fake_"):
        backend = FakeProviderForBackendV2().backend(backend_name)
    else:
        backend = QiskitRuntimeService().backend(backend_name)
    properties = backend.properties()

    specs = [(qubits, layers, seed) for qubits in QUBITS for layers in LAYERS for seed in args.seeds]

    circuits, idealvals, features_list = [], [], []
    for qubits, layers, seed in specs:
        circuit, features = make_circuit(qubits, layers, seed)
        observable = SparsePauliOp("I" * (qubits - 1) + "Z")
        ideal = float(Statevector.from_instruction(circuit).expectation_value(observable).real)
        circuits.extend(fold(circuit, scale) for scale in scales)
        idealvals.append(ideal)
        features_list.append(features)

    print(f"Prepared {len(circuits)} circuits (qubits={list(QUBITS)}) for backend {backend_name}.")
    print(f"Backend status: {backend.status()}")

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuits = pm.run(circuits)

    sampler = Sampler(mode=backend)
    job = sampler.run(isa_circuits, shots=SHOTS)
    print(f"Submitted job_id={job.job_id()}. Waiting for result...")
    result = job.result()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (qubits, layers, seed) in enumerate(specs):
        values, ones = [], []
        for j in range(len(scales)):
            counts = result[len(scales) * index + j].data.meas.get_counts()
            assert sum(counts.values()) == SHOTS
            ones.append(sum(count for bits, count in counts.items() if bits[-1] == "1"))
            values.append(1 - 2 * ones[-1] / SHOTS)
        z0_ones, noisy = ones[0], values[0]
        ideal = idealvals[index]
        zne = {}
        if args.zne:
            linear, richardson = extrapolate(values)
            zne = {"z0_scale3": values[1], "z0_scale5": values[2],
                   "zne_linear": linear, "zne_richardson": richardson}
        rows.append({
            "circuit_id": f"q{qubits}_l{layers}_s{seed:02d}",
            "qubits": qubits, "layers": layers, "seed": seed,
            **features_list[index],
            "backend": backend_name,
            "backend_version": properties.backend_version if properties else None,
            "calibration_time": properties.last_update_date.isoformat() if properties else None,
            "job_id": job.job_id(),
            "shots": SHOTS,
            "z0_ones": z0_ones,
            "ideal_z0": ideal,
            "noisy_z0": noisy,
            "delta": ideal - noisy,
            **zne,
        })

    suffix = "" if (list(args.seeds) == list(TEST_SEEDS) and not args.zne) else "_" + "_".join(
        [f"s{seed}" for seed in args.seeds] + (["zne"] if args.zne else []))
    csv_path = OUTPUT / f"real_device_test_results_{backend_name}{suffix}.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = OUTPUT / f"manifest_{backend_name}{suffix}.json"
    manifest = {
        "backend": backend_name,
        "job_id": job.job_id(),
        "qubits": list(QUBITS),
        "layers": list(LAYERS),
        "seeds": list(args.seeds),
        "zne_scales": list(scales),
        "shots": SHOTS,
        "n_circuits": len(rows),
    }
    with manifest_path.open("w") as file:
        json.dump(manifest, file, indent=2)

    print(f"\nSaved {len(rows)} real-device rows to {csv_path}")
    for row in rows:
        print(f"  {row['circuit_id']}: ideal={row['ideal_z0']:+.4f} noisy={row['noisy_z0']:+.4f} "
              f"delta={row['delta']:+.4f}")


if __name__ == "__main__":
    main()
