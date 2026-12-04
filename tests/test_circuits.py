"""The generator builds the circuits that ran, and the circuits do what the post says they do.

Each of the 35 circuit files under data/circuits is compared with what `walkmem.circuits.build` makes for the
same kind, strip, basis and number of rounds:

  - the gates, their layers and the order of the measurements must be identical;
  - the detectors must describe the same checks in every round;
  - the logical readout must be the same up to products of detectors.

`walkmem.circuits.differences` makes the comparison and says why the detectors are not compared line by line.
"""

from collections import defaultdict

import pytest
import stim

from walkmem import circuits, data
from walkmem.circuits import ANNOTATIONS, differences

def quiet(circuit: stim.Circuit) -> bool:
    """With no noise, no detector fires and the logical readout never moves."""
    events, flips = circuit.compile_detector_sampler().sample(64, separate_observables=True)
    return not events.any() and not flips.any()


def distance(circuit: stim.Circuit) -> int:
    """The fewest faults on CZ gates that flip the logical readout and fire no detector (the graphlike distance)."""
    noisy = stim.Circuit()
    for op in circuit:
        noisy.append(op)
        if op.name == "CZ":
            noisy.append("DEPOLARIZE2", op.targets_copy(), 1e-3)
    return len(noisy.shortest_graphlike_error())


def shipped() -> list[tuple[str, dict, int]]:
    """Each circuit file with one run that used it and its number of qubits."""
    files = data.manifest()["circuit_files"]
    first_run = {}
    for run in data.runs():
        first_run.setdefault(run["circuit"], run)
    return [(name, first_run[name], files[name]["qubits"]) for name in sorted(files)]


@pytest.mark.parametrize("name,run,qubits", shipped(), ids=[s[0].split("/")[-1] for s in shipped()])
def test_generator_builds_what_ran(name, run, qubits):
    built, chip = circuits.build(run["kind"], run["patch"], run["basis"], run["rounds"], qubits)
    assert differences(built, data.circuit(run)) == []
    assert [chip[q] for q in range(len(chip))] == data.manifest()["circuit_files"][name]["chip_qubits"]


def test_all_35_files_are_covered():
    assert len(shipped()) == 35


@pytest.mark.parametrize("kind", ["walking", "black", "white"])
@pytest.mark.parametrize("rounds", [1, 2, 3, 6, 7])
def test_no_detector_fires_without_noise(kind, rounds):
    for patch, basis in (("7x3", "Z"), ("5x3", "Z"), ("3x7", "X")):
        if basis == "X" and kind != "walking":
            continue
        assert quiet(circuits.build(kind, patch, basis, rounds)[0]), (kind, patch, basis, rounds)
    if kind == "black":
        assert quiet(circuits.build("black", "7x3", "Z", rounds, qubits=41)[0])


@pytest.mark.parametrize("patch,basis,expected", [("7x3", "Z", 7), ("5x3", "Z", 5), ("3x7", "X", 7), ("3x5", "X", 5)])
def test_distance_of_the_protected_direction(patch, basis, expected):
    kinds = ["walking"] if basis == "X" else ["walking", "black", "white"]
    for kind in kinds:
        assert distance(circuits.build(kind, patch, basis, 3)[0]) == expected, kind
    if basis == "Z":
        du, dv = (int(n) for n in patch.split("x"))
        small = len(circuits.Strip(du, dv).register(compact=True))
        assert distance(circuits.build("black", patch, basis, 3, qubits=small)[0]) == expected


def rounds_of(circuit: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """The operations of each round: a round ends with its mid-circuit measurement."""
    out, current = [], []
    for op in circuit:
        if op.name in ("QUBIT_COORDS", "R", "TICK") or op.name in ANNOTATIONS:
            continue
        current.append(op)
        if op.name == "MR":
            out.append(current)
            current = []
    return out


@pytest.mark.parametrize("kind", ["walking", "black", "white"])
def test_four_cz_layers_and_at_most_four_cz_per_measured_qubit(kind):
    """ "They each run four two-qubit CZ gates with their data neighbors" and "no extra layers of CZ gates"."""
    for a_round in rounds_of(circuits.build(kind, "7x3", "Z", 6)[0]):
        layers = [op for op in a_round if op.name == "CZ"]
        assert len(layers) == 4
        count = defaultdict(int)
        for op in layers:
            for t in op.targets_copy():
                count[t.value] += 1
        measured = [t.value for t in a_round[-1].targets_copy()]
        assert max(count[q] for q in measured) == 4


def test_walking_resets_every_qubit_at_least_every_second_round():
    """ "Each qubit then passes through a reset every second round"."""
    circuit, chip = circuits.build("walking", "7x3", "Z", 12)
    last_reset = {q: -1 for q in chip}
    for r, a_round in enumerate(rounds_of(circuit)):
        for t in a_round[-1].targets_copy():
            assert r - last_reset[t.value] <= 2
            last_reset[t.value] = r
    assert all(11 - r <= 1 for r in last_reset.values())


def test_data_on_black_uses_the_poor_link_in_every_round():
    """ "The bad placement uses one poor link between two qubits in every round"."""
    poor = set(data.layout()["poor_link"])
    uses = {}
    for kind in ("black", "white", "walking"):
        circuit, chip = circuits.build(kind, "7x3", "Z", 8)
        uses[kind] = []
        for a_round in rounds_of(circuit):
            targets = [t.value for op in a_round if op.name == "CZ" for t in op.targets_copy()]
            uses[kind].append(any({chip[a], chip[b]} == poor for a, b in zip(targets[::2], targets[1::2])))
    assert all(uses["black"])
    assert uses["walking"] == [True, False] * 4
    assert uses["white"] == [True] + [False] * 7
