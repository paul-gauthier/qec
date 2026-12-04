"""Run the experiment again on ibm_phoenix, and read the run with the code that read ours.

A job is a list of memory circuits, each run for a few thousand shots. `plan` lists them, `estimate` says how many
seconds of processor time IBM should bill, and `submit` sends the job. Nothing is sent and nothing is billed unless
`submit` is called. A finished run is saved in a folder laid out like data/, so `analyze` decodes it with the decoder
that decoded the runs of the post.

The patch does not move. If the chip has changed since December 2026 and one of the fifty qubits is now broken, the
report printed before a submission says so, and the run measures the chip as it is.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import stim

from . import analysis, compile, data
from .decode import decode_run

CHIP = "ibm_phoenix"
OVERHEAD = 1.43  # billed seconds per second of shots, measured on the jobs of this repository; yours may differ
REP_DELAY_S = 1.0e-6  # the wait between shots
PROFILES = {
    "default": (2000, [("walking", 25), ("walking", 75), ("walking", 150), ("walking", 250), ("walking", 350), ("black", 150), ("white", 150)]),
    "smoke": (100, [("walking", 5)]),
}
# A qubit or link past one of these limits is named before a job is sent.
MIN_T1_US, MAX_READOUT_ERROR, MAX_PULSE_ERROR, MAX_CZ_ERROR = 20.0, 0.25, 0.01, 0.05


def plan(profile: str, shots: int | None = None) -> list[dict]:
    """The circuits of a job. "default" runs the circuits of both figures of the post; "smoke" is one short circuit."""
    default_shots, circuits = PROFILES[profile]
    return [{"name": f"{kind}_7x3_Z_r{rounds}", "kind": kind, "patch": "7x3", "basis": "Z", "rounds": rounds,
             "shots": shots or default_shots} for kind, rounds in circuits]


def circuit_for(item: dict) -> tuple[stim.Circuit, list[int]]:
    """The Stim circuit of a planned run and the chip qubit of each of its qubits.

    The generator builds it on the full register of fifty qubits, the form in which the static placements ran
    beside the walking circuit on December 1. Without the generator, a circuit that ran before is read from
    data/circuits/.
    """
    try:
        from . import circuits
    except ImportError:
        name = item["name"] + ("" if item["kind"] == "walking" else "_50q")
        entry = data.manifest()["circuit_files"].get(f"circuits/{name}.stim")
        if entry is None:
            raise SystemExit(f"{item['name']} is not among the shipped circuits, and walkmem.circuits is missing")
        return stim.Circuit.from_file(str(data.DATA / "circuits" / f"{name}.stim")), entry["chip_qubits"]
    circuit, where = circuits.build(item["kind"], item["patch"], item["basis"], item["rounds"])
    return circuit, [where[q] for q in range(circuit.num_qubits)]


def _number(value) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def calibration_now(backend, job: str = "new", job_id: str | None = None) -> dict:
    """What IBM reports about the chip right now, in the layout of the files under data/calibration/."""
    target, props = backend.target, backend.properties()
    faulty = set(props.faulty_qubits()) if props is not None else set()

    def reported(read, q: int, scale: float = 1.0) -> float | None:
        try:
            value = _number(read(q))
        except Exception:  # IBM leaves out a value that it could not measure
            return None
        return value * scale if value else None

    def entry(op: str, where: tuple[int, ...]):
        return target[op].get(where) if op in target.operation_names else None

    qubits = {}
    for q in range(backend.num_qubits):
        info = {"t1_us": reported(props.t1, q, 1e6), "t2_us": reported(props.t2, q, 1e6),
                "readout_error": reported(props.readout_error, q), "faulty": q in faulty}
        for op, error, duration in (("sx", "sx_error", "sx_ns"), ("measure", None, "measure_ns"),
                                    ("measure_2", "measure_2_error", "measure_2_ns"),
                                    ("measure_reset_2", "measure_reset_2_error", "measure_reset_2_ns")):
            found = entry(op, (q,))
            if error:
                info[error] = None if found is None else _number(found.error)
            info[duration] = None if found is None or found.duration is None else float(found.duration) * 1e9
        qubits[str(q)] = info
    links: dict[str, dict] = {}
    for (u, v), found in target["cz"].items():
        key = f"{min(u, v)}-{max(u, v)}"
        error = None if found is None else _number(found.error)
        link = links.setdefault(key, {"u": min(u, v), "v": max(u, v), "cz_error": error,
                                      "cz_ns": None if found is None or found.duration is None else float(found.duration) * 1e9})
        if error is not None and (link["cz_error"] is None or error > link["cz_error"]):
            link["cz_error"] = error  # the two directions of a link can differ: keep the worse
    last_update = str(props.last_update_date) if props is not None else None
    readouts = [i["measure_reset_2_ns"] for i in qubits.values() if i["measure_reset_2_ns"] is not None]
    cz_errors = [link["cz_error"] for link in links.values() if link["cz_error"] is not None]
    return {
        "what": f"Calibration of {backend.name} as IBM reported it when this job was built. `prior` is what the decoder "
                "starts from; `at_submission` holds the same values with the gate and readout durations.",
        "job": job, "job_id": job_id, "chip": backend.name,
        "prior": {"last_update": last_update, "measure_reset_2_ns_median": float(np.median(readouts)),
                  "cz_error_median": float(np.median(cz_errors)), "qubits": qubits, "links": links},
        "at_submission": {"last_update": last_update, "dt_ns": float(target.dt) * 1e9,
                          "default_rep_delay_us": _number(getattr(backend, "default_rep_delay", None) or 0.0) * 1e6,
                          "qubits": qubits, "links": links},
    }


def patch_report(calibration: dict, built: list[tuple[stim.Circuit, list[int]]]) -> list[str]:
    """Print the state of the patch's qubits and links, and return a warning for each one that looks broken."""
    cal = calibration["prior"]
    qubits = sorted({q for _, where in built for q in where})
    links = set()
    for circuit, where in built:
        for inst in circuit.flattened():
            if inst.name == "CZ":
                ts = [where[t.value] for t in inst.targets_copy()]
                links.update((min(a, b), max(a, b)) for a, b in zip(ts[::2], ts[1::2]))
    warnings = []
    for q in qubits:
        info = cal["qubits"][str(q)]
        readout = info["measure_2_error"] if info["measure_2_error"] is not None else (info["readout_error"] or 0.0)
        why = [text for bad, text in ((info["faulty"], "it is flagged as faulty"),
                                      (info["t1_us"] is not None and info["t1_us"] < MIN_T1_US, f"T1 is {info['t1_us'] or 0:.0f} us"),
                                      (readout > MAX_READOUT_ERROR, f"readout error is {readout:.0%}"),
                                      ((info["sx_error"] or 0.0) > MAX_PULSE_ERROR, f"pulse error is {info['sx_error'] or 0:.1%}")) if bad]
        if why:
            warnings.append(f"qubit {q}: " + ", ".join(why))
    for a, b in sorted(links):
        link = cal["links"].get(f"{a}-{b}")
        if link is None:
            warnings.append(f"link {a}-{b}: the chip reports no CZ gate here")
        elif link.get("faulty") or (link["cz_error"] or 0.0) > MAX_CZ_ERROR:
            warnings.append(f"link {a}-{b}: CZ error is {link['cz_error'] or 0:.1%}" + (", and it is flagged as faulty" if link.get("faulty") else ""))

    def median(values: list) -> float:
        return float(np.median([v for v in values if v is not None]))

    infos = [cal["qubits"][str(q)] for q in qubits]
    print(f"The patch on {calibration['chip']} (calibration of {cal['last_update']}): {len(qubits)} qubits, {len(links)} links.")
    print(f"  median T1 {median([i['t1_us'] for i in infos]):.0f} us, T2 {median([i['t2_us'] for i in infos]):.0f} us, "
          f"readout error {median([i['measure_2_error'] for i in infos]):.2%}, "
          f"CZ error {median([(cal['links'].get(f'{a}-{b}') or {}).get('cz_error') for a, b in links]):.2%}")
    for line in warnings:
        print("  WARNING " + line)
    if not warnings:
        print("  No qubit or link of the patch is past the limits.")
    return warnings


def estimate(items: list[dict], built: list[tuple[stim.Circuit, list[int]]], backend) -> float:
    """Billed seconds to expect. It also checks each compiled circuit and stores its round time in `items`."""
    shot_seconds = 0.0
    for item, (circuit, where) in zip(items, built):
        if compile.events_without_noise(circuit, compile.to_ibm(circuit, where, backend), shots=32):
            raise SystemExit(f"{item['name']}: the compiled circuit fails its check without noise")
        item["round_time_us"] = round(compile.round_time_us(circuit, where, backend, item["rounds"]), 4)
        item["seconds"] = item["shots"] * item["rounds"] * item["round_time_us"] * 1e-6
        shot_seconds += item["seconds"]
    return max(shot_seconds * OVERHEAD, shortest_bill())


def shortest_bill() -> float:
    """The smallest bill among our own jobs. A short job has cost at least this much."""
    return min(float(job["billed_seconds"]) for job in data.job_ledger() if float(job["billed_seconds"] or 0) > 0)


def save_run(folder: Path, job_id: str | None, items: list[dict], built: list, calibration: dict) -> Path:
    """Write the circuits, the calibration and a manifest, in the layout of data/. The shots come later."""
    manifest = {"what": "One job on ibm_phoenix, in the layout of data/ of this repository.", "chip": calibration["chip"],
                "shots_format": data.manifest()["shots_format"],
                "jobs": {"new": {"job_id": job_id, "submitted_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "billed_seconds": None, "calibration": "calibration/new.json"}},
                "circuit_files": {}, "runs": []}
    (folder / "circuits").mkdir(parents=True, exist_ok=True)
    (folder / "calibration").mkdir(exist_ok=True)
    (folder / "calibration" / "new.json").write_text(json.dumps(calibration, indent=1))
    for item, (circuit, where) in zip(items, built):
        path = f"circuits/{item['name']}.stim"
        circuit.to_file(str(folder / path))
        manifest["circuit_files"][path] = {"qubits": circuit.num_qubits, "measurements": circuit.num_measurements,
                                           "detectors": circuit.num_detectors, "chip_qubits": list(where),
                                           "sha256": hashlib.sha256((folder / path).read_bytes()).hexdigest()}
        manifest["runs"].append({"job": "new", "name": item["name"], "kind": item["kind"], "patch": item["patch"],
                                 "basis": item["basis"], "rounds": item["rounds"], "shots": item["shots"], "circuit": path,
                                 "shots_file": f"shots/new/{item['name']}.b8", "weights_period": 2 if item["kind"] == "walking" else 1,
                                 "round_time_us": item["round_time_us"]})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return folder


def submit(items: list[dict], instance: str, max_seconds: float, runs_dir: Path) -> Path:
    """Send the job to ibm_phoenix. This is the only function that spends processor time."""
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    backend = QiskitRuntimeService(instance=instance).backend(CHIP)
    built = [circuit_for(item) for item in items]
    calibration = calibration_now(backend)
    patch_report(calibration, built)
    seconds = estimate(items, built, backend)
    print(f"Expected bill: {seconds:.1f} s of processor time. Your limit: {max_seconds:.0f} s.")
    if seconds > max_seconds:
        raise SystemExit("Not sent: the estimate is above --max-seconds.")
    compiled = [(compile.to_ibm(circuit, where, backend), None, item["shots"]) for item, (circuit, where) in zip(items, built)]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = save_run(runs_dir / stamp, None, items, built, calibration)  # everything but the shots, before the job exists
    sampler = SamplerV2(mode=backend)
    sampler.options.execution.rep_delay = REP_DELAY_S
    sampler.options.max_execution_time = int(math.ceil(max_seconds))  # IBM stops the job at this many seconds
    job = sampler.run(compiled)
    print(f"Sent: job {job.job_id()}.", flush=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["jobs"]["new"]["job_id"] = job.job_id()
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    folder = folder.rename(folder.with_name(f"{stamp}_{job.job_id()}"))
    print(f"Its circuits and calibration are in {folder}. If this program stops, read the job with --fetch {job.job_id()}.")
    return fetch(folder, instance)


def fetch(folder: Path, instance: str) -> Path:
    """Wait for the job of a saved run, then write its shots and its bill into the folder."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    manifest = json.loads((folder / "manifest.json").read_text())
    job = QiskitRuntimeService(instance=instance).job(manifest["jobs"]["new"]["job_id"])
    start = time.time()
    while not job.in_final_state():
        print(f"  {dt.datetime.now():%H:%M:%S} job {job.job_id()} is {job.status()}; IBM gives no finish time for a queued job", flush=True)
        time.sleep(60 if time.time() - start > 120 else 15)
    result = job.result()  # raises if the job failed or was cancelled
    for a_run, pub in zip(manifest["runs"], result):
        bits = pub.data[next(iter(pub.data.keys()))].to_bool_array(order="little")  # column k is measurement k
        path = folder / a_run["shots_file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        stim.write_shot_data_file(data=bits, path=str(path), format="b8", num_measurements=bits.shape[1])
        a_run["shots"], a_run["sha256"] = int(bits.shape[0]), hashlib.sha256(path.read_bytes()).hexdigest()
    usage = (job.metrics() or {}).get("usage", {})
    manifest["jobs"]["new"]["billed_seconds"] = usage.get("qpu_charge_time_seconds", usage.get("quantum_seconds"))
    manifest["jobs"]["new"]["ended_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Saved the shots of {len(manifest['runs'])} circuits in {folder}. IBM billed {manifest['jobs']['new']['billed_seconds']} s.")
    return folder


def _read_from(folder: str) -> None:
    """Point walkmem.data at a saved run in place of data/."""
    data.DATA = Path(folder).resolve()
    data.manifest.cache_clear()
    data.calibration.cache_clear()


def analyze(folder: Path, processes: int = 4) -> list[dict]:
    """Decode a saved run and print what the post reports: lifetimes, the decay over depths, the two placements."""
    _read_from(str(folder))
    runs = data.runs()
    print(f"Decoding {len(runs)} circuits of {folder} on {processes} processes; a long circuit takes a minute or two.", flush=True)
    with mp.Pool(processes, initializer=_read_from, initargs=(str(folder),)) as pool:
        rows = pool.map(decode_run, runs, chunksize=1)
    for a_run, row in zip(runs, rows):
        row["kind"] = a_run["kind"]
        row["eps"], row["eps_se"] = analysis.error_per_round(row["p"], row["p_se"], row["rounds"])
        row["T_L"], row["T_L_se"] = analysis.lifetime(row["eps"], row["eps_se"], row["round_time_us"])
        print(f"  {row['name']:20s} {row['rounds']:3d} rounds, {row['shots']} shots: {row['errors']:4d} logical errors, "
              f"eps_L = {100 * row['eps']:.3f} ± {100 * row['eps_se']:.3f} %, T_L = {row['T_L']:.0f} ± {row['T_L_se']:.0f} us")
    walking = sorted((r for r in rows if r["kind"] == "walking"), key=lambda r: r["rounds"])
    if len(walking) >= 3:
        fit = analysis.fit_decay([r["rounds"] for r in walking], [r["p"] for r in walking], [r["shots"] for r in walking])
        t_l, t_l_se = analysis.lifetime(fit["eps"], fit["eps_se"], float(np.mean([r["round_time_us"] for r in walking])))
        print(f"Walking, fit over {len(walking)} depths: eps_L = {100 * fit['eps']:.3f} ± {100 * fit['eps_se']:.3f} %, "
              f"T_L = {t_l:.0f} ± {t_l_se:.0f} us, A = {fit['A']:.3f}")
    for black in (r for r in rows if r["kind"] == "black"):
        for white in (r for r in rows if r["kind"] == "white" and r["rounds"] == black["rounds"]):
            value, se = analysis.ratio(black["eps"], black["eps_se"], white["eps"], white["eps_se"])
            print(f"Placements at {black['rounds']} rounds: eps_L with data on black is {value:.2f} ± {se:.2f} times eps_L with data on white")
    return rows
