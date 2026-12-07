"""Save a new IBM Quantum API key and check that hardware is reachable.

The key is typed in hidden (not echoed, not stored in shell history) and saved
by Qiskit to ~/.qiskit/qiskit-ibm.json, outside the repository.

Usage:
    uv run --group analysis experiments/ibm_setup.py                  # ask for the key, save it, check access
    uv run --group analysis experiments/ibm_setup.py --instance CRN   # same, for a specific instance
    uv run --group analysis experiments/ibm_setup.py --check          # only check the saved key
"""

import argparse
import getpass
import sys

from qiskit_ibm_runtime import QiskitRuntimeService

CHANNEL = "ibm_quantum_platform"
MIN_QUBITS = 8


def check():
    try:
        service = QiskitRuntimeService()
    except Exception as error:  # noqa: BLE001
        text = str(error)
        if "No matching instances" in text:
            print("Ключ приймається, але в акаунті немає жодного instance Qiskit Runtime.")
            print("Відкрийте https://quantum.cloud.ibm.com/instances і створіть instance (Open plan безкоштовний).")
            print("Якщо акаунт trial призупинено, його треба оновити або створити новий акаунт.")
        elif "401" in text or "nauthorized" in text or "API key" in text:
            print("Ключ не приймається. Створіть новий на https://quantum.cloud.ibm.com (API key).")
        else:
            print(f"Не вдалося підключитися: {text}")
        return False

    print("Instances:")
    for instance in service.instances():
        print(f"  {instance.get('name')}  plan={instance.get('plan')}")
    try:
        usage = service.usage()
        print(f"Використання: {usage}")
    except Exception:  # noqa: BLE001
        pass

    backends = service.backends(operational=True, simulator=False, min_num_qubits=MIN_QUBITS)
    if not backends:
        print("Немає доступних пристроїв.")
        return False
    print("Доступні пристрої (черга):")
    for backend in sorted(backends, key=lambda b: b.status().pending_jobs):
        print(f"  {backend.name:<16} {backend.num_qubits} кубітів, задач у черзі: {backend.status().pending_jobs}")
    print("\nГотово. Далі: uv run --group analysis experiments/real_device_validation.py")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only check the saved key")
    parser.add_argument("--instance", default=None, help="instance CRN or name (optional)")
    args = parser.parse_args()

    if not args.check:
        token = getpass.getpass("IBM Quantum API key (не відображається): ").strip()
        if not token:
            sys.exit("Порожній ключ.")
        QiskitRuntimeService.save_account(channel=CHANNEL, token=token, instance=args.instance,
                                          overwrite=True, set_as_default=True)
        print("Ключ збережено в ~/.qiskit/qiskit-ibm.json (поза репозиторієм).")
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
