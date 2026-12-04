"""The compiler gives circuits that still correct errors, with the round times in the manifest; the runner plans a job.

These tests need the extra `ibm` (uv run --extra ibm pytest). They send nothing to IBM and need no account.
"""

import json
import shutil

import pytest

pytest.importorskip("qiskit")

from walkmem import compile, data, ibm  # noqa: E402


def backend_of(job: str):
    return compile.offline_backend(data.calibration(job))


def test_round_time_of_every_run_is_the_one_in_the_manifest():
    for a_run in data.runs():
        got = compile.round_time_us(data.circuit(a_run), data.chip_qubits(a_run), backend_of(a_run["job"]), a_run["rounds"])
        assert abs(got - a_run["round_time_us"]) < 5e-5, (a_run["job"], a_run["name"], got)


def test_compiled_circuits_give_no_event_without_noise():
    shortest = {}  # the shortest run of each circuit shape
    for a_run in data.runs():
        shape = (a_run["kind"], a_run["patch"], a_run["basis"], len(data.chip_qubits(a_run)))
        if shape not in shortest or a_run["rounds"] < shortest[shape]["rounds"]:
            shortest[shape] = a_run
    assert len(shortest) >= 10
    for a_run in shortest.values():
        circuit, where = data.circuit(a_run), data.chip_qubits(a_run)
        compiled = compile.to_ibm(circuit, where, backend_of(a_run["job"]))
        assert compiled.num_qubits == 120 and compiled.num_clbits == circuit.num_measurements
        assert set(compiled.count_ops()) <= {"rz", "sx", "x", "cz", "delay", "barrier", "reset", "measure_2", "measure_reset_2"}
        assert compile.events_without_noise(circuit, compiled, shots=64) == 0, a_run["name"]


def test_a_missing_gate_is_caught_by_the_check_without_noise():
    a_run = data.run("nov30_c", "black_7x3_Z_r5_41q")
    circuit, where = data.circuit(a_run), data.chip_qubits(a_run)
    compiled = compile.to_ibm(circuit, where, backend_of("nov30_c"))
    gates = [i for i, inst in enumerate(compiled.data) if inst.operation.name == "cz"]
    broken = compiled.copy_empty_like()
    for i, inst in enumerate(compiled.data):
        if i != gates[len(gates) // 2]:  # leave out one CZ gate from the middle of the circuit
            broken.append(inst)
    assert compile.events_without_noise(circuit, broken, shots=64) > 0


def test_the_default_job_runs_the_circuits_of_both_figures():
    items = ibm.plan("default")
    assert [(i["kind"], i["rounds"]) for i in items] == [("walking", 25), ("walking", 75), ("walking", 150), ("walking", 250),
                                                         ("walking", 350), ("black", 150), ("white", 150)]
    assert {i["shots"] for i in items} == {2000}
    assert [(i["kind"], i["rounds"], i["shots"]) for i in ibm.plan("smoke")] == [("walking", 5, 100)]


def test_the_smoke_job_builds_and_is_estimated_at_the_smallest_bill():
    items = ibm.plan("smoke")
    built = [ibm.circuit_for(item) for item in items]
    billed = ibm.estimate(items, built, backend_of("dec1_c"))
    assert len(built[0][1]) == 50 and abs(items[0]["round_time_us"] - 1.716) < 1e-3
    assert 0 < sum(item["seconds"] for item in items) < 0.01  # the shots themselves take almost no time
    assert billed == ibm.shortest_bill()  # but no job of ours was billed less than this


def test_a_saved_run_is_decoded_like_the_runs_of_the_post(tmp_path, capsys):
    """Lay two shipped runs out as a new job would be saved, and decode them: the counts must be the expected ones."""
    names = ["black_7x3_Z_r5_41q", "black_7x3_Z_r15_41q"]
    runs = [data.run("nov30_c", name) for name in names]
    items = [{**{k: r[k] for k in ("name", "kind", "patch", "basis", "rounds", "shots", "round_time_us")}} for r in runs]
    built = [(data.circuit(r), data.chip_qubits(r)) for r in runs]
    expected = json.loads((data.DATA.parent / "expected.json").read_text())["logical_errors"]
    sources = [data.DATA / r["shots_file"] for r in runs]
    home = data.DATA
    try:
        folder = ibm.save_run(tmp_path / "run", "none", items, built, data.calibration("nov30_c"))
        (folder / "shots" / "new").mkdir(parents=True)
        for name, source in zip(names, sources):
            shutil.copy(source, folder / "shots" / "new" / f"{name}.b8")
        rows = ibm.analyze(folder, processes=1)
    finally:
        ibm._read_from(str(home))
    for name, row in zip(names, rows):
        assert [row["errors"], row["shots"]] == expected[f"nov30_c/{name}"]
    assert "T_L" in capsys.readouterr().out
