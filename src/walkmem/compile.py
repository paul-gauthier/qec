"""From a Stim circuit to the circuit that ran on IBM's chip, and the time that one round of it takes.

The circuits of this repository use five operations: reset, H, CZ, a measure-and-reset in the middle of the
circuit, and a final measurement. The chip runs CZ as it is, and H becomes rz(pi/2), sx, rz(pi/2). The mid-circuit
readout is IBM's `measure_reset_2`, which reads a qubit and returns it to |0>, and the final readout is `measure_2`.

A readout takes over a microsecond, and the qubits that are not being read have to wait for it. Each of them gets
four evenly spaced X pulses in that window (the CPMG-4 sequence), which undo slow drifts of its phase.

Qubit k of the Stim circuit runs on the chip qubit `chip_qubits[k]`, and classical bit k holds measurement k of the
Stim circuit, so a shot of the compiled circuit reads straight back into Stim.
"""

from __future__ import annotations

import math

import numpy as np
import stim
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Delay, Instruction, Measure, Reset
from qiskit.circuit.library import CZGate, RZGate, SXGate, XGate
from qiskit.converters import circuit_to_dag
from qiskit.providers import BackendV2, Options
from qiskit.transpiler import InstructionProperties, Target
from qiskit.transpiler.passes import ALAPScheduleAnalysis

LEAD_IDLE_NS = 320.0  # every qubit waits this long before its first pulse
READOUT_MARGIN_NS = 32.0  # the X pulses stay this far inside the readout window
READOUTS = ("measure_reset_2", "measure_2", "measure")
ANNOTATIONS = ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")


class _OfflineBackend(BackendV2):
    """Knows the chip's gates and their durations, and cannot run anything."""

    def __init__(self, target: Target):
        super().__init__(name="offline")
        self._target = target

    @property
    def target(self) -> Target:
        return self._target

    @property
    def max_circuits(self) -> None:
        return None

    @classmethod
    def _default_options(cls) -> Options:
        return Options()

    def run(self, *args, **kwargs):
        raise NotImplementedError("this backend only describes the chip")


def offline_backend(calibration: dict) -> BackendV2:
    """A stand-in for the chip, built from a calibration file under data/calibration/.

    It carries the gate set and the durations that IBM reported when the job was submitted. That is all the
    compiler and the round time need, so neither needs an IBM account.
    """
    cal = calibration["at_submission"]
    target = Target(num_qubits=len(cal["qubits"]), dt=float(cal.get("dt_ns") or 4.0) * 1e-9)
    ops: dict[str, dict] = {name: {} for name in ("rz", "sx", "x", "delay", "measure", "reset", "measure_2", "measure_reset_2", "cz")}
    for key, info in cal["qubits"].items():
        q = (int(key),)
        pulse = float(info.get("sx_ns") or 32.0) * 1e-9
        readout = float(info.get("measure_2_ns") or 1140.0) * 1e-9
        ops["rz"][q] = InstructionProperties(duration=0.0)  # a change of phase reference, not a pulse
        ops["sx"][q] = InstructionProperties(duration=pulse)
        ops["x"][q] = InstructionProperties(duration=pulse)
        ops["delay"][q] = None
        ops["measure"][q] = InstructionProperties(duration=float(info.get("measure_ns") or 1340.0) * 1e-9)
        ops["reset"][q] = InstructionProperties(duration=400.0e-9)
        ops["measure_2"][q] = InstructionProperties(duration=readout)
        ops["measure_reset_2"][q] = InstructionProperties(duration=float(info.get("measure_reset_2_ns") or info.get("measure_2_ns") or 1140.0) * 1e-9)
    for link in cal["links"].values():
        duration = InstructionProperties(duration=float(link.get("cz_ns") or 68.0) * 1e-9)
        ops["cz"][(int(link["u"]), int(link["v"]))] = duration
        ops["cz"][(int(link["v"]), int(link["u"]))] = duration
    gates = {"rz": RZGate(0.0), "sx": SXGate(), "x": XGate(), "delay": Delay(0), "measure": Measure(), "reset": Reset(),
             "measure_2": Instruction("measure_2", 1, 1, []), "measure_reset_2": Instruction("measure_reset_2", 1, 1, []),
             "cz": CZGate()}
    for name, gate in gates.items():
        target.add_instruction(gate, ops[name])
    return _OfflineBackend(target)


def _layers(circuit: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """The gates of the circuit, grouped by the TICKs that separate its layers."""
    layers: list[list[stim.CircuitInstruction]] = [[]]
    for inst in circuit.flattened():
        if inst.name == "TICK":
            layers.append([])
        elif inst.name not in ANNOTATIONS:
            layers[-1].append(inst)
    return [layer for layer in layers if layer]


def to_ibm(circuit: stim.Circuit, chip_qubits: list[int], backend: BackendV2) -> QuantumCircuit:
    """Compile a circuit of this repository for `backend`: the live chip, or `offline_backend(...)`."""
    target = backend.target
    n = len(chip_qubits)
    dt_ns = float(target.dt) * 1e9
    read_and_reset = target.operation_from_name("measure_reset_2")
    read = target.operation_from_name("measure_2")
    pulse_ns = float(np.median([target["x"][(q,)].duration * 1e9 for q in chip_qubits]))
    readout_ns = float(np.median([target["measure_reset_2"][(q,)].duration * 1e9 for q in chip_qubits]))
    # CPMG-4 in the readout window: wait, X, wait, X, wait, X, wait, X, wait, with half waits at the two ends.
    spare_ns = max(0.0, max(0.0, readout_ns - READOUT_MARGIN_NS) - 4.0 * pulse_ns)
    end_wait = max(1, int(round((spare_ns / 8.0) / dt_ns)))
    mid_wait = max(1, int(round((spare_ns / 4.0) / dt_ns)))

    qc = QuantumCircuit(n, circuit.num_measurements)
    for q in range(n):
        qc.delay(max(1, int(round(LEAD_IDLE_NS / dt_ns))), q, unit="dt")
    qc.barrier()

    layers = _layers(circuit)
    bit = 0
    for i, layer in enumerate(layers):
        if all(inst.name in ("M", "MR") for inst in layer):
            qc.barrier()
            busy = set()
            for inst in layer:
                for t in inst.targets_copy():
                    qc.append(read_and_reset if inst.name == "MR" else read, [t.value], [bit])
                    busy.add(t.value)
                    bit += 1
            if i < len(layers) - 1:  # after the final readout nobody is left waiting
                for q in range(n):
                    if q not in busy:
                        qc.delay(end_wait, q, unit="dt")
                        for pulse in range(4):
                            qc.x(q)
                            qc.delay(end_wait if pulse == 3 else mid_wait, q, unit="dt")
            qc.barrier()
            continue
        for inst in layer:
            qs = [t.value for t in inst.targets_copy()]
            if inst.name == "H":
                for q in qs:
                    qc.rz(math.pi / 2.0, q)
                    qc.sx(q)
                    qc.rz(math.pi / 2.0, q)
            elif inst.name == "CZ":
                for a, b in zip(qs[::2], qs[1::2]):
                    qc.cz(a, b)
            elif inst.name == "R":
                for q in qs:
                    qc.reset(q)
            else:
                raise ValueError(f"the compiler has no rule for {inst.name}; the circuits here use R, H, CZ, MR and M")
        qc.barrier()
    if bit != circuit.num_measurements:
        raise ValueError("the compiled circuit does not measure what the Stim circuit measures")
    return transpile(qc, backend=backend, initial_layout=list(chip_qubits), optimization_level=0)


def round_time_us(circuit: stim.Circuit, chip_qubits: list[int], backend: BackendV2, rounds: int) -> float:
    """The time of one round of error correction, in microseconds.

    The compiled circuit is scheduled with every gate as late as it can go, which is what the chip does. Each
    readout layer ends at a barrier, and the answer is the mean spacing of those ends from the first round to the
    last. A round is four layers of CZ, the H gates around them, and one readout.
    """
    target = backend.target
    dag = circuit_to_dag(to_ibm(circuit, chip_qubits, backend))
    schedule = ALAPScheduleAnalysis(target=target)
    schedule.run(dag)
    start = schedule.property_set["node_start_time"]  # in units of the chip's time step, target.dt
    ends, in_readout = [], False
    for node in dag.topological_op_nodes():
        if node.name in READOUTS:
            in_readout = True
        elif node.name == "barrier" and in_readout:
            ends.append(start[node])
            in_readout = False
    if len(ends) < 3 or rounds < 2:
        raise ValueError("a round time needs a circuit of at least two rounds")
    return (ends[-2] - ends[0]) * (float(target.dt) * 1e6) / float(rounds - 1)


def events_without_noise(circuit: stim.Circuit, compiled: QuantumCircuit, shots: int = 256) -> int:
    """Simulate the compiled circuit with no noise, and count its detection events and logical flips.

    The count must be zero. The compiled gates are read back into Stim one by one, so the check covers the gate
    translation, the choice of qubits and the order of the classical bits.
    """
    used = sorted({compiled.find_bit(q).index for inst in compiled.data for q in inst.qubits})
    local = {q: i for i, q in enumerate(used)}
    quarter_turns = {1: "S", 2: "Z", 3: "S_DAG"}
    rebuilt = stim.Circuit()
    rebuilt.append("R", range(len(used)))
    bit_of_measurement: list[int] = []
    for inst in compiled.data:
        name = inst.operation.name
        qs = [local[compiled.find_bit(q).index] for q in inst.qubits]
        if name in ("barrier", "delay"):
            continue
        if name == "rz":
            turns = float(inst.operation.params[0]) / (math.pi / 2.0)
            if abs(turns - round(turns)) > 1e-6:
                raise ValueError("an rz that is not a multiple of pi/2")
            if int(round(turns)) % 4:
                rebuilt.append(quarter_turns[int(round(turns)) % 4], qs)
        elif name in ("sx", "x", "cz", "reset"):
            rebuilt.append({"sx": "SQRT_X", "x": "X", "cz": "CZ", "reset": "R"}[name], qs)
        elif name in READOUTS:
            rebuilt.append("MR" if name == "measure_reset_2" else "M", qs)
            bit_of_measurement.append(compiled.find_bit(inst.clbits[0]).index)
        else:
            raise ValueError(f"an instruction that the chip does not run: {name}")
    sampled = rebuilt.compile_sampler(seed=999).sample(shots=shots)
    record = np.zeros((shots, circuit.num_measurements), dtype=np.bool_)
    record[:, bit_of_measurement] = sampled
    events, flips = circuit.compile_m2d_converter().convert(measurements=record, separate_observables=True)
    return int(events.sum()) + int(flips.sum())
