"""The files under data/ are the files that the manifest describes."""

import hashlib

from walkmem import data


def digest(path) -> str:
    return hashlib.sha256((data.DATA / path).read_bytes()).hexdigest()


def test_every_file_has_the_recorded_hash():
    manifest = data.manifest()
    for name, info in manifest["circuit_files"].items():
        assert digest(name) == info["sha256"], name
    for item in manifest["runs"] + manifest["census"]["circuits"]:
        assert digest(item["shots_file"]) == item["sha256"], item["shots_file"]


def test_shots_fit_their_circuits():
    assert len(data.runs()) == 47
    for a_run in data.runs():
        circuit, shots = data.circuit(a_run), data.shots(a_run)
        assert shots.shape == (a_run["shots"], circuit.num_measurements), a_run["name"]
        assert len(data.chip_qubits(a_run)) == circuit.num_qubits
        assert circuit.num_observables == 1


def test_the_ledger_adds_up():
    ledger = data.job_ledger()
    assert len(ledger) == 28 and sum(job["status"] == "cancelled" for job in ledger) == 1
    assert sum(int(job["billed_seconds"]) for job in ledger) == 264
    assert all(abs(float(job["charge_usd"]) - 1.60 * int(job["billed_seconds"])) < 1e-9 for job in ledger)
    assert sum(bool(job["in_this_repository"]) for job in ledger) == len(data.manifest()["jobs"]) == 6
