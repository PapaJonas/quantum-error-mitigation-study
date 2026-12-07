"""Collect the extended synthetic dataset (100 seeds, 10 noise profiles).

Same circuits and measurement as experiments/collect_data.py, with two changes:
  1. 100 seeds instead of 20, so validation and test have 10 seeds each
     instead of 2 (more stable metrics).
  2. Two more noise profiles from packaged calibration snapshots of the same
     IBM Heron r2 devices we ran on: fake_fez and fake_kingston. They are
     compiled like the real runs (preset pass manager, optimization_level=1).

Seeds 0..19 keep their original split from data/manifest.json, so the original
test seeds (10, 18) stay in test and the real-device rows stay comparable.
Seeds 20..99 are split 64 / 8 / 8 with a fixed shuffle.

Usage:
    uv run --group analysis experiments/collect_extended.py
"""

import csv
import hashlib
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path

from qiskit import transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeKingston

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import LAYERS, QUBITS, SHOTS, SIMULATOR_SEED, make_circuit, profiles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "extended"
SEEDS = range(100)
NEW_SPLIT_SEED = 20261207


def split_of_seed():
    original = json.loads((ROOT / "data" / "manifest.json").read_text())["split_seeds"]
    splits = {seed: split for split, seeds in original.items() for seed in seeds}
    new = list(range(20, 100))
    random.Random(NEW_SPLIT_SEED).shuffle(new)
    for seed in new[:64]:
        splits[seed] = "train"
    for seed in new[64:72]:
        splits[seed] = "validation"
    for seed in new[72:]:
        splits[seed] = "test"
    return splits


def all_profiles():
    for name, simulator, capacity in profiles():
        yield name, simulator, capacity, None
    for backend_class in (FakeFez, FakeKingston):
        backend = backend_class()
        pass_manager = generate_preset_pass_manager(
            backend=backend, optimization_level=1, seed_transpiler=SIMULATOR_SEED)
        yield backend.name, AerSimulator.from_backend(backend), max(QUBITS), pass_manager


def main():
    splits = split_of_seed()
    circuits = []
    for qubits in QUBITS:
        for layers in LAYERS:
            for seed in SEEDS:
                circuit, features = make_circuit(qubits, layers, seed)
                observable = SparsePauliOp("I" * (qubits - 1) + "Z")
                ideal = float(Statevector.from_instruction(circuit).expectation_value(observable).real)
                measured = circuit.copy()
                measured.measure_all()
                circuits.append((qubits, layers, seed, ideal, features, measured))

    rows = []
    for profile, simulator, capacity, pass_manager in all_profiles():
        selected = [item for item in circuits if item[0] <= capacity]
        logical = [item[-1] for item in selected]
        if pass_manager is None:
            compiled = transpile(logical, simulator, optimization_level=0,
                                 seed_transpiler=SIMULATOR_SEED)
        else:
            compiled = pass_manager.run(logical)
        result = simulator.run(compiled, shots=SHOTS, seed_simulator=SIMULATOR_SEED).result()
        for index, (qubits, layers, seed, ideal, features, _) in enumerate(selected):
            counts = result.get_counts(index)
            assert sum(counts.values()) == SHOTS
            # Qiskit shows logical qubit 0 at the right end of each bit string.
            z0_ones = sum(count for bits, count in counts.items() if bits[-1] == "1")
            noisy = 1 - 2 * z0_ones / SHOTS
            rows.append({
                "circuit_id": f"q{qubits}_l{layers}_s{seed:02d}",
                "split": splits[seed], "qubits": qubits, "layers": layers, "seed": seed,
                **features, "noise_profile": profile, "shots": SHOTS, "z0_ones": z0_ones,
                "ideal_z0": ideal, "noisy_z0": noisy, "delta": ideal - noisy,
            })
        print(f"{profile}: {len(selected)} circuits done", flush=True)

    keys = {(row["circuit_id"], row["noise_profile"]) for row in rows}
    assert len(keys) == len(rows)
    leak = {}
    for row in rows:
        leak.setdefault(row["circuit_id"], set()).add(row["split"])
    assert all(len(value) == 1 for value in leak.values())
    rows.sort(key=lambda row: (row["qubits"], row["layers"], row["seed"], row["noise_profile"]))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset = OUTPUT / "extended_expectations.csv"
    with dataset.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.10f}" if isinstance(value, float) else value
                             for key, value in row.items()})

    snapshots = {}
    for backend_class in (FakeFez, FakeKingston):
        backend = backend_class()
        snapshots[backend.name] = backend.properties().last_update_date.isoformat()
    manifest = {
        "source": "local Qiskit Aer simulation and packaged fake-backend snapshots; no hardware runs",
        "observable": "Z on logical qubit 0",
        "qubits": QUBITS, "layers": LAYERS, "seeds": list(SEEDS), "shots": SHOTS,
        "simulator_seed": SIMULATOR_SEED, "new_split_seed": NEW_SPLIT_SEED,
        "split_seeds": {split: sorted(seed for seed, value in splits.items() if value == split)
                        for split in ("train", "validation", "test")},
        "noise_profiles": sorted({row["noise_profile"] for row in rows}),
        "rows": len(rows),
        "heron_snapshot_times": snapshots,
        "versions": {package: version(package) for package in
                     ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")},
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(rows)} rows to {dataset}")


if __name__ == "__main__":
    main()
