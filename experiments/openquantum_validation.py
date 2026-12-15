"""Run the benchmark circuits on real devices through Open Quantum (Rigetti, IQM).

Same circuits, seeds, shots and folding as real_device_validation.py (IBM).
One paid task here holds several benchmark circuits side by side on separate
groups of qubits, because the free plan allows only about 25 tasks:
  * all circuits of a task have the same number of layers and the same noise
    scale, so they finish at about the same time;
  * the seeds rotate over the qubit groups, so test and calibration circuits
    use the same qubits.
Gates are sent in a verbatim box: the provider must not simplify folded copies.

The key is read from OPENQUANTUM_SDK_KEY or ~/.openquantum/sdk-key.json:
    {"client_id": "s_...", "client_secret": "..."}

Usage:
    uv run --group analysis --group openquantum experiments/openquantum_validation.py plan    --backend rigetti:cepheus-1-108q
    uv run --group analysis --group openquantum experiments/openquantum_validation.py submit  --backend rigetti:cepheus-1-108q
    uv run --group analysis --group openquantum experiments/openquantum_validation.py collect --run <run_id>
    uv run --group analysis experiments/analyze_real_device.py

plan    builds and checks everything and asks the server for prices; runs nothing.
submit  shows the total price, asks, sends the tasks and saves their ids at once.
        --limit 1 sends one trial task; submit --run <run_id> sends the rest.
collect waits for the tasks and writes the CSV. It can be repeated safely.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from qiskit import transpile
from qiskit.quantum_info import SparsePauliOp, Statevector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_data import LAYERS, QUBITS, SHOTS, make_circuit  # noqa: E402
from zne_baseline import extrapolate, fold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "real_device"
SPLITS = json.loads((ROOT / "data" / "manifest.json").read_text())["split_seeds"]
SEEDS = SPLITS["test"] + SPLITS["validation"]  # [10, 18, 3, 6]
KEY_FILE = Path(os.environ.get("OPENQUANTUM_SDK_KEY", "~/.openquantum/sdk-key.json")).expanduser()

# label in the results, qubit groups per task, noise scales, native gates, and the
# number of the first qubit on the device (calibration files always count from 0)
DEVICES = {
    "rigetti:cepheus-1-108q": {"label": "rigetti_cepheus", "sets": 4, "scales": (1, 3, 5),
                               "basis": ["rz", "sx", "x", "cz"], "first_qubit": 0},
    "iqm:emerald": {"label": "iqm_emerald", "sets": 2, "scales": (1,), "basis": ["r", "cz"],
                    "first_qubit": 1},
}


# ---------- Open Quantum access ----------

def connect():
    from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth
    from openquantum_sdk.clients import ManagementClient, SchedulerClient

    if not KEY_FILE.exists():
        sys.exit(f"Немає ключа: {KEY_FILE}")
    auth = ClientCredentialsAuth(creds=ClientCredentials(**json.loads(KEY_FILE.read_text())))
    management, scheduler = ManagementClient(auth=auth), SchedulerClient(auth=auth)
    return management, scheduler, management.list_user_organizations().organizations[0].id


def load_calibration(scheduler, backend):
    info = scheduler.get_backend_class(backend)
    response = requests.get(info["calibration_data_url"], timeout=60)
    response.raise_for_status()
    pairs = info["constraint_data"]["topology"]["coupling_map"]  # pairs that are switched on right now
    return {**response.json(), "live_pairs": pairs}, info["calibration_updated_at"]


# ---------- qubit groups ----------

def device_graph(calibration, first_qubit):
    """Coupled pairs with CZ fidelity, and readout fidelity per qubit.

    IQM numbers qubits from 1, but Open Quantum checks the same program as if it
    counted from 0. So only pairs that exist in both numberings can be used.
    """
    readout = {int(name.strip("$")): data["readout"]["fidelity"]["value"]
               for name, data in calibration["qubits"].items() if (data.get("readout") or {}).get("fidelity")}
    live = {frozenset(pair) for pair in calibration["live_pairs"]}
    edges = {}
    for gate in calibration["gates"]:
        if gate["name"] != "cz" or not gate.get("fidelity"):
            continue
        a, b = (int(q.strip("$")) for q in gate["qubits"])
        shifted = frozenset((a + first_qubit, b + first_qubit))
        if a in readout and b in readout and frozenset((a, b)) in live and shifted in live:
            edges.setdefault(a, {})[b] = edges.setdefault(b, {})[a] = gate["fidelity"]["value"]
    return edges, readout


def best_path(edges, readout, used, length, rng, tries=400):
    """Random walks; keep the line of free qubits with the highest fidelity."""
    best, best_score = None, -math.inf
    free = [q for q in edges if q not in used]
    for _ in range(tries):
        path = [rng.choice(free)]
        score = math.log(max(readout[path[0]], 1e-3))
        while len(path) < length:
            options = [q for q in edges[path[-1]] if q not in used and q not in path]
            if not options:
                break
            step = rng.choice(options)
            score += math.log(max(edges[path[-1]][step], 1e-3)) + math.log(max(readout[step], 1e-3))
            path.append(step)
        if len(path) == length and score > best_score:
            best, best_score = path, score
    return best, best_score


def choose_groups(calibration, sets, first_qubit, rounds=150):
    """Separate lines of 8, 6, 4 and 2 qubits, `sets` of each size."""
    edges, readout = device_graph(calibration, first_qubit)
    rng = random.Random(42)
    best, best_score = None, -math.inf
    for _ in range(rounds):
        used, groups, total = set(), [{} for _ in range(sets)], 0.0
        for size in sorted(QUBITS, reverse=True):
            for index in range(sets):
                path, score = best_path(edges, readout, used, size, rng)
                if path is None:
                    break
                groups[index][size] = path
                used.update(path)
                total += score
        if all(len(group) == len(QUBITS) for group in groups) and total > best_score:
            best, best_score = groups, total
    if best is None:
        sys.exit("Не вдалося розкласти схеми по кубітах пристрою.")
    return best


# ---------- circuits ----------

def native(circuit, basis):
    """Native gates only, fixed qubit order. Barriers keep folded copies intact."""
    return transpile(circuit, basis_gates=basis, optimization_level=1,
                     initial_layout=list(range(circuit.num_qubits)), seed_transpiler=42)


def gate_lines(circuit, path, first_qubit):
    lines = []
    for item in circuit.data:
        name = item.operation.name
        if name in ("barrier", "measure"):
            continue
        args = [float(p) for p in item.operation.params]
        if name in ("sx", "x"):
            name, args = "rx", [math.pi / 2 if name == "sx" else math.pi]
        elif name == "r":
            name = "prx"
        elif name not in ("rz", "cz"):
            raise ValueError(f"Неочікуваний вентиль {name}")
        wires = ", ".join(f"${path[circuit.find_bit(q).index] + first_qubit}" for q in item.qubits)
        params = f"({', '.join(repr(a) for a in args)})" if args else ""
        lines.append(f"{name}{params} {wires};")
    return lines


def build_tasks(config, groups):
    """One task = one QASM program with several benchmark circuits."""
    tasks = []
    sets = config["sets"]
    chunks = [SEEDS[i:i + sets] for i in range(0, len(SEEDS), sets)]
    for scale in config["scales"]:
        for layer_index, layers in enumerate(LAYERS):
            for chunk_index, chunk in enumerate(chunks):
                members, gates = [], []
                for position, seed in enumerate(chunk):
                    group = groups[(position + layer_index) % sets]
                    for qubits in QUBITS:
                        circuit, _ = make_circuit(qubits, layers, seed)
                        compiled = native(fold(circuit, scale), config["basis"])
                        check_compiled(circuit, compiled)
                        gates += gate_lines(compiled, group[qubits], config["first_qubit"])
                        members.append({"qubits": qubits, "layers": layers, "seed": seed, "path": group[qubits]})
                # Classical bits follow the physical qubit order, so the result
                # reads the same whether the provider sorts by bit or by qubit.
                order = sorted(q for member in members for q in member["path"])
                qasm = "\n".join([
                    "OPENQASM 3.0;", f"bit[{len(order)}] c;", "#pragma braket verbatim", "box {", *gates, "}",
                    *(f"c[{i}] = measure ${q + config['first_qubit']};" for i, q in enumerate(order)), ""])
                tasks.append({"name": f"x{scale}_l{layers}_{chunk_index}", "scale": scale, "order": order,
                              "members": members, "qasm": qasm})
    return tasks


def check_compiled(circuit, compiled):
    """The compiled (and folded) circuit must give the same exact Z on qubit 0."""
    plain = compiled.remove_final_measurements(inplace=False)
    if abs(exact_z(circuit)[0] - exact_z(plain)[0]) > 1e-6:
        raise AssertionError("Скомпільована схема не збігається з початковою")


def exact_z(circuit):
    state = Statevector.from_instruction(circuit)
    n = circuit.num_qubits
    return [float(state.expectation_value(SparsePauliOp("I" * (n - 1 - q) + "Z" + "I" * q)).real) for q in range(n)]


# ---------- sending ----------

def prepare(scheduler, org, backend, task):
    """Upload and get a price. The server also validates the program here."""
    from openquantum_sdk.models import JobPreparationCreate

    upload = scheduler.upload_job_input(file_content=task["qasm"].encode())
    response = scheduler.prepare_job(JobPreparationCreate(
        organization_id=org, backend_class_id=backend, name=f"qem {task['name']}", upload_endpoint_id=upload,
        job_subcategory_id="oth:oth", configuration_data={"shots": SHOTS, "disable_qubit_rewiring": True}))
    result = scheduler.wait_for_preparation(response.id)  # raises if the program is rejected
    return response.id, scheduler.choose_plan_and_priority(result, "public", "standard")


def balance_of(management, org):
    balance = management.get_credit_balance(org)
    return balance.spark_credits, balance.full_credits


def plan_or_submit(args):
    from openquantum_sdk.models import JobCreate

    management, scheduler, org = connect()
    if args.run:  # continue a run on the same qubits
        path, state = load_state(args.run)
        config, groups = DEVICES[state["backend"]], [{int(k): v for k, v in g.items()} for g in state["groups"]]
    else:
        config = DEVICES[args.backend]
        calibration, calibrated_at = load_calibration(scheduler, args.backend)
        groups = choose_groups(calibration, config["sets"], config["first_qubit"])
        run_id = f"{args.backend.split(':')[0]}{datetime.now(timezone.utc):%Y%m%d%H%M}"
        path = OUTPUT / f"openquantum_run_{config['label']}_{run_id}.json"
        state = {"run_id": run_id, "backend": args.backend, "label": config["label"], "shots": SHOTS,
                 "calibration_time": calibrated_at, "scales": list(config["scales"]), "groups": groups, "tasks": []}
    sent = {task["name"] for task in state["tasks"]}
    tasks = [task for task in build_tasks(config, groups) if task["name"] not in sent][:args.limit]
    prepared = [prepare(scheduler, org, state["backend"], task) for task in tasks]
    total = sum(choice.total_cost for _, choice in prepared)
    free, paid = balance_of(management, org)
    print(f"Пристрій: {state['backend']}, калібрування {state['calibration_time']}")
    print(f"Задач: {len(tasks)} (уже відправлено {len(sent)}), кубітів у задачі: "
          f"{[len(task['order']) for task in tasks]}, по {SHOTS} shots")
    print(f"Ціна: {total} кредитів. Баланс: {free} безкоштовних, {paid} платних.")
    if args.command == "plan" or not tasks:
        return
    if total > free:
        sys.exit("Безкоштовних кредитів не вистачає, нічого не відправлено.")
    if not args.yes and input("Відправити? [y/N] ").strip().lower() != "y":
        sys.exit("Скасовано.")

    if not args.run:
        (OUTPUT / f"calibration_{state['label']}_{state['run_id']}.json").write_text(json.dumps(calibration) + "\n")
    for task, (preparation_id, choice) in zip(tasks, prepared):
        job = scheduler.create_job(JobCreate(
            job_preparation_id=preparation_id, execution_plan_id=choice.execution_plan_id,
            queue_priority_id=choice.queue_priority_id))
        state["tasks"].append({"job_id": job.id, "price_credits": choice.total_cost,
                               **{k: task[k] for k in ("name", "scale", "order", "members")}})
        path.write_text(json.dumps(state) + "\n")  # saved after every task, so no sent id is lost
        print(f"  {task['name']}: {job.id}")
    print(f"Відправлено. Далі: collect --run {state['run_id']}")


def load_state(run_id):
    path = next(OUTPUT.glob(f"openquantum_run_*_{run_id}.json"), None)
    if path is None:
        sys.exit(f"Немає запуску {run_id}")
    return path, json.loads(path.read_text())


# ---------- results ----------

def read_counts(output, width):
    """Counts as {bit string with c[0] on the right: n}."""
    counts = output.get("counts", output) if isinstance(output, dict) else output
    clean = {key.replace(" ", ""): int(value) for key, value in counts.items()}
    if any(len(key) != width or set(key) - {"0", "1"} for key in clean) or sum(clean.values()) != SHOTS:
        raise ValueError("Неочікуваний формат результату")
    return clean


def z_values(counts, order, path, reverse):
    """Z of every logical qubit of one benchmark circuit."""
    values = []
    for physical in path:
        index = order.index(physical)
        ones = sum(n for bits, n in counts.items() if bits[index if reverse else len(order) - 1 - index] == "1")
        values.append(1 - 2 * ones / SHOTS)
    return values


def collect(args):
    _, state = load_state(args.run)
    stem = f"{state['label']}_{state['run_id']}"
    counts_path = OUTPUT / f"counts_{stem}.json"
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    _, scheduler, _ = connect()
    deadline = time.time() + args.wait * 60
    while True:
        statuses = {}
        for task in state["tasks"]:
            if task["name"] in counts:
                continue
            try:
                job = scheduler.get_job(task["job_id"])
                output = scheduler.download_job_output(job) if job.status == "Completed" else None
            except requests.RequestException as error:  # a dropped connection; try again in a minute
                statuses[task["name"]] = type(error).__name__
                continue
            statuses[task["name"]] = job.status
            if output is not None:
                counts[task["name"]] = read_counts(output, len(task["order"]))
                counts_path.write_text(json.dumps(counts, sort_keys=True) + "\n")
        waiting = {name: status for name, status in statuses.items() if status != "Completed"}
        print(f"{datetime.now():%H:%M} готово {len(counts)}/{len(state['tasks'])} {waiting or ''}", flush=True)
        if not waiting:
            break
        failed = [task for task in state["tasks"] if waiting.get(task["name"]) in ("Failed", "Canceled")]
        if failed:
            for task in failed:
                print(f"  {task['name']}: {scheduler.get_job(task['job_id']).message}")
            sys.exit("Частина задач не виконалась (кредити за них повертаються).")
        if time.time() > deadline:
            sys.exit("Ще в черзі. Запустіть collect пізніше.")
        time.sleep(60)
    expected = len(state["scales"]) * len(LAYERS) * math.ceil(len(SEEDS) / len(state["groups"]))
    if len(counts) < expected:
        print(f"Відправлено лише {len(counts)} з {expected} задач. Решта: submit --run {args.run}")
    write_rows(state, counts, stem, complete=len(counts) == expected)


def measured_values(state, counts):
    """Exact and measured Z of every logical qubit of every finished circuit."""
    import numpy as np

    measured = {reverse: {} for reverse in (False, True)}
    exact = {}
    for task in state["tasks"]:
        if task["name"] not in counts:
            continue
        for member in task["members"]:
            key = (member["qubits"], member["layers"], member["seed"])
            exact.setdefault(key, exact_z(make_circuit(*key)[0]))
            for reverse in measured:
                measured[reverse][(*key, task["scale"])] = z_values(
                    counts[task["name"]], task["order"], member["path"], reverse)
    # The bit order is checked on the neighbour qubits only (1, 2, ...), never on
    # the studied qubit 0, so this choice cannot improve the reported numbers.
    agreement = {}
    for reverse, values in measured.items():
        pairs = [(exact[key[:3]][q], z[q]) for key, z in values.items() if key[3] == 1 for q in range(1, key[0])]
        agreement[reverse] = float(np.corrcoef(np.array(pairs).T)[0, 1])
    reverse = max(agreement, key=agreement.get)
    return exact, measured[reverse], agreement


def write_rows(state, counts, stem, complete):
    exact, measured, agreement = measured_values(state, counts)
    print(f"Кореляція сусідніх кубітів з еталоном: c[0] справа {agreement[False]:.2f}, зліва {agreement[True]:.2f}")

    if not complete:
        return
    split_of = {seed: split for split, seeds in SPLITS.items() for seed in seeds}
    paths = {(m["qubits"], m["layers"], m["seed"]): m["path"] for t in state["tasks"] for m in t["members"]}
    rows = []
    for qubits, layers, seed in sorted(exact):
        _, features = make_circuit(qubits, layers, seed)
        values = [measured[(qubits, layers, seed, scale)][0] for scale in state["scales"]]
        ideal, noisy = exact[(qubits, layers, seed)][0], values[0]
        zne = {}
        if len(values) == 3:
            linear, richardson = extrapolate(values)
            zne = {"z0_scale3": values[1], "z0_scale5": values[2], "zne_linear": linear, "zne_richardson": richardson}
        rows.append({
            "circuit_id": f"q{qubits}_l{layers}_s{seed:02d}", "qubits": qubits, "layers": layers, "seed": seed,
            "seed_split": split_of[seed], **features, "backend": state["label"], "backend_version": None,
            "calibration_time": state["calibration_time"], "job_id": state["run_id"], "shots": SHOTS,
            "z0_ones": round((1 - noisy) / 2 * SHOTS), "physical_qubits": " ".join(map(str, paths[(qubits, layers, seed)])),
            "ideal_z0": ideal, "noisy_z0": noisy, "delta": ideal - noisy, **zne})
    path = OUTPUT / f"real_device_results_{stem}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Збережено {len(rows)} рядків: {path}")
    print("Далі: uv run --group analysis experiments/analyze_real_device.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "submit", "collect"))
    parser.add_argument("--backend", choices=sorted(DEVICES), default="rigetti:cepheus-1-108q")
    parser.add_argument("--run", help="run id printed by submit")
    parser.add_argument("--limit", type=int, help="send only the first N tasks, e.g. 1 as a trial")
    parser.add_argument("--wait", type=int, default=0, help="minutes to wait in collect")
    parser.add_argument("--yes", action="store_true", help="do not ask before sending")
    args = parser.parse_args()
    if args.command == "collect":
        if not args.run:
            parser.error("collect потребує --run")
        collect(args)
    else:
        plan_or_submit(args)


if __name__ == "__main__":
    main()
