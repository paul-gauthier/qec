"""Build the memory circuits: the walking circuit and the two static placements.

The code is a rotated surface code in its XZZX form, cut to a strip of du by dv data qubits. Sites are pairs
(x, y). A check acts with Z on its two data neighbours along y and with X on its two neighbours along x, so
one round is four layers of CZ gates with Hadamards between them. A memory circuit prepares the data in a
product state, runs some number of rounds, and reads the data out.

The strip can sit on the same qubits in two ways, one step along y apart. For the 7x3 strip on ibm_phoenix,
x runs down the rows of the chip and y along its columns, and the two placements differ in colour: in the one
called "black" the data qubits are on the black squares of the checkerboard, in "white" on the white ones.

Three circuits come out of this:

  walking   the data moves from black to white and back, one step per round. The qubit that held the data is
            measured and reset as the data leaves it, so no qubit goes more than two rounds without a reset.
  black     a static circuit: the data stays on black, and the checks are read on measure qubits.
  white     the same with the data on white. It starts on black and takes one walking step before it
            settles, so that all three circuits start from the same preparation.

A detector is a parity of measurements that the circuit fixes when nothing goes wrong. The rule is the same
for all three circuits. A round reads every check of the placement it starts on, and it leaves a record for
every check of the placement it ends on. A detector compares a record with the next reading.
"""

from __future__ import annotations

from collections import defaultdict

import stim

Site = tuple[int, int]
OTHER = {"black": "white", "white": "black"}
STEP = {"black": 1, "white": -1}  # the direction along y in which the data leaves each placement
# Which sideways neighbour a static check meets first. One fault on a measure qubit can spread to two data
# qubits, and this order decides which two. With 1 every circuit here keeps its full distance, in both bases
# (the tests check it). With 0 the 7x3 circuit drops to distance 4.
HOOK = 1


class Strip:
    """The sites of a du x dv strip: data and checks of both placements, and the spare qubits at the edges."""

    def __init__(self, du: int, dv: int):
        if du < 2 or dv < 2:
            raise ValueError("the strip needs at least two data qubits each way")
        self.du, self.dv = du, dv
        black = {(u + v, v - u + du - 1) for u in range(du) for v in range(dv)}
        white = {(x, y + 1) for x, y in black}
        self.data = {"black": black, "white": white}
        # A walking step reads the boundary checks of the edge it leaves on spare qubits beyond that edge.
        low = {(u, du - 2 - u) for u in range(0, du - 1, 2)}
        low |= {(du + v, v) for v in range(dv - 1) if (du - 1 + v) % 2 == 0}
        high = {(v, v + du + 1) for v in range(1, dv - 1, 2)}
        high |= {(u + dv, du + dv - 1 - u) for u in range(du - 1) if (u + dv) % 2 == 0}
        self.spare = {"black": low, "white": high}
        # The checks of a placement sit on sites of the other colour: those with four data neighbours, those
        # at the edge next to the other placement's spare qubits, and this placement's own spare qubits.
        self.checks = {}
        for place, sites in self.data.items():
            bulk = {c for c in self.data[OTHER[place]] if all(n in sites for n in around(c))}
            edge = {(x, y - STEP[place]) for x, y in self.spare[OTHER[place]]}
            self.checks[place] = bulk | edge | self.spare[place]

    def register(self, compact: bool) -> list[Site]:
        """The qubits of a circuit, in order. The compact register holds only what a static circuit on black uses."""
        if compact:
            return sorted(self.data["black"] | self.checks["black"])
        return sorted(self.data["black"] | self.data["white"] | self.spare["black"] | self.spare["white"])

    def logical(self, place: str, basis: str, walked: bool) -> list[Site]:
        """The data qubits whose readout gives the logical value: a line of sites across the strip.

        The line starts on the edge of the strip. A walking step carries it along, and it does not come back
        to the edge: once the data has walked, the line on black lies one row in.
        """
        if basis == "Z":
            edge = [(self.du - 1 + v, v) for v in range(self.dv)]
            inner = [(x - 1, y + 1) for x, y in edge]
        else:
            edge = [(u, self.du - 1 - u) for u in range(self.du)]
            inner = [(x + 1, y + 1) for x, y in edge]
        if place == "white":
            return [(x, y + 1) for x, y in edge]
        return inner if walked else edge


def around(site: Site) -> list[Site]:
    x, y = site
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


class _Record:
    """Appends operations to a Stim circuit and remembers where each measurement landed."""

    def __init__(self, sites: list[Site]):
        self.circuit = stim.Circuit()
        self.qubit = {s: i for i, s in enumerate(sites)}
        self.measured = 0
        for site, q in self.qubit.items():
            self.circuit.append("QUBIT_COORDS", [q], [site[1], site[0]])

    def gate(self, name: str, sites) -> None:
        targets = [self.qubit[s] for s in sites]
        if targets:
            self.circuit.append(name, targets)

    def layer(self, name: str, sites) -> None:
        """One layer of single-qubit gates, or of CZ gates given as pairs of sites."""
        self.gate(name, [s for pair in sites for s in pair] if name == "CZ" else sites)
        self.circuit.append("TICK")

    def measure(self, name: str, sites) -> dict[Site, int]:
        self.gate(name, sites)
        where = {s: self.measured + i for i, s in enumerate(sites)}
        self.measured += len(sites)
        return where


def _walking_round(rec: _Record, strip: Strip, start: str):
    """One walking step: the data leaves the placement `start`, and its old sites are measured and reset.

    The sites ahead of the data play the measure qubits for three CZ layers. The fourth layer swaps the
    roles: it leaves the data on those sites and the values of the checks on the old data sites, which are
    then measured. The checks on the trailing edge are read on spare qubits.
    """
    end, step = OTHER[start], STEP[start]
    src, dst, spare = strip.data[start], strip.data[end], strip.spare[start]

    def ahead(s: Site) -> Site:
        return (s[0], s[1] + step)

    def behind(s: Site) -> Site:
        return (s[0], s[1] - step)

    lengthwise = [(a, ahead(a)) for a in sorted(dst | spare) if ahead(a) in src]
    opened = {a for a, _ in lengthwise}
    helpers = opened | {behind(s) for s in strip.spare[end]} | spare
    beside = [(s, a) for s in src for a in ((s[0] - 1, s[1]), (s[0] + 1, s[1])) if a in helpers]
    sideways = sorted({tuple(sorted(pair)) for pair in beside})
    parity = 0 if start == "black" else 1
    early = [pair for pair in sideways if min(pair[0][0], pair[1][0]) % 2 == parity]
    late = [pair for pair in sideways if min(pair[0][0], pair[1][0]) % 2 != parity]

    rec.layer("H", sorted(opened))
    rec.layer("CZ", lengthwise)
    rec.layer("H", sorted(src | (helpers - opened)))
    rec.layer("CZ", early)
    rec.layer("CZ", late)
    rec.layer("H", sorted(dst | spare))
    rec.layer("CZ", [(s, ahead(s)) for s in sorted(src)])
    rec.layer("H", sorted(src))
    m = rec.measure("MR", sorted(src | spare))
    rec.circuit.append("TICK")

    # A check of the placement the data leaves is read on the site behind it, or on its own spare qubit.
    reading = {c: [m[c]] if c in spare else [m[behind(c)]] for c in strip.checks[start]}
    # A check of the placement the data arrives on is new if it sits on a spare qubit, and the first reading of
    # a new check is fixed. Any other check continues a parity that this round measured on the check's own
    # site, together with the spare qubit behind that site if there is one.
    record = {}
    for c in strip.checks[end]:
        if c in strip.spare[end]:
            record[c] = []
        else:
            record[c] = ([m[behind(c)]] if behind(c) in spare else []) + [m[c]]
    return reading, record, end


def _static_round(rec: _Record, strip: Strip, place: str):
    """One round with the data at rest on `place`: each check is gathered on its measure qubit and read out."""
    data, checks = strip.data[place], sorted(strip.checks[place])
    early, late = [], []
    for c in checks:
        side = -1 if (c[0] % 2) ^ HOOK == 0 else 1
        early += [(c, n) for n in [(c[0] + side, c[1])] if n in data]
        late += [(c, n) for n in [(c[0] - side, c[1])] if n in data]

    rec.layer("H", checks)
    rec.layer("CZ", [(c, (c[0], c[1] + 1)) for c in checks if (c[0], c[1] + 1) in data])
    rec.layer("H", sorted(data))
    rec.layer("CZ", early)
    rec.layer("CZ", late)
    rec.layer("H", sorted(data))
    rec.layer("CZ", [(c, (c[0], c[1] - 1)) for c in checks if (c[0], c[1] - 1) in data])
    rec.layer("H", checks)
    m = rec.measure("MR", checks)
    rec.circuit.append("TICK")
    reading = {c: [m[c]] for c in checks}
    return reading, reading, place


def memory(
    kind: str, du: int, dv: int, basis: str, rounds: int, compact: bool = False
) -> tuple[stim.Circuit, list[Site]]:
    """A memory circuit on a du x dv strip, and the site of each of its qubits.

    `basis` is "Z" to store |0>, which a distance du protects, or "X" to store |+>, with a distance dv.
    `compact` leaves out the qubits that only the walking circuit needs. It exists for the static circuit on
    black, which first ran that way.
    """
    if kind not in ("walking", "black", "white") or basis not in ("Z", "X") or rounds < 1:
        raise ValueError(f"cannot build {kind!r} in basis {basis!r} for {rounds} rounds")
    if compact and kind != "black":
        raise ValueError("only the static circuit on black has a compact form")
    strip = Strip(du, dv)
    sites = strip.register(compact)
    rec = _Record(sites)
    # A check acts with X on the data at x + 1 and x - 1 and with Z on the data at its own x. To store |0>
    # the data at odd x starts in |+> and the rest in |0>, so every check at even x is fixed from the start.
    # To store |+> the two parities trade places.
    plus_parity = 1 if basis == "Z" else 0

    def fixed(check: Site) -> bool:
        return check[0] % 2 != plus_parity

    rec.gate("R", sites)
    rec.layer("H", [s for s in sorted(strip.data["black"]) if s[0] % 2 == plus_parity])

    detectors = []  # (number of the check in its placement, round, measurements)
    place, record = "black", None
    for r in range(rounds):
        numbered = list(enumerate(sorted(strip.checks[place])))
        if kind == "walking" or (kind == "white" and r == 0):
            reading, new_record, new_place = _walking_round(rec, strip, place)
        else:
            reading, new_record, new_place = _static_round(rec, strip, place)
        if r == 0:
            detectors += [(k, 0, reading[c]) for k, c in numbered if fixed(c)]
        else:
            detectors += [(k, r, record[c] + reading[c]) for k, c in numbered]
        place, record = new_place, new_record

    # Read the data out in the basis it was prepared in. Each check that this basis can see is compared
    # with the product of the data qubits it acts on.
    data = sorted(strip.data[place])
    turned = [s for s in data if s[0] % 2 == plus_parity]
    if turned:
        rec.layer("H", turned)
    final = rec.measure("M", data)
    for k, c in enumerate(sorted(strip.checks[place])):
        if fixed(c):
            detectors.append((k, rounds, record[c] + [final[n] for n in sorted(around(c)) if n in final]))

    for k, r, measurements in detectors:
        rec.circuit.append("DETECTOR", [stim.target_rec(i - rec.measured) for i in sorted(measurements)], [k, r])
    line = sorted(final[s] for s in strip.logical(place, basis, walked=kind != "black"))
    rec.circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - rec.measured) for i in line], 0)
    return rec.circuit, sites


# Where each strip sat on ibm_phoenix: the chip row and column of site (0, 0), and whether the strip is
# turned a quarter turn, so that x runs along the columns of the chip and y down its rows.
PLACEMENTS = {
    ("7x3", "Z"): (3, 0, False),
    ("5x3", "Z"): (5, 0, False),
    ("3x7", "X"): (2, 9, True),
    ("3x5", "X"): (4, 7, True),
}
CHIP_COLUMNS = 10
HALF_TURN = (14, 9)  # a half turn about the middle of rows 3 to 11 and columns 0 to 9, where the 7x3 strip sits


def chip_qubit(site: Site, patch: str, basis: str, half_turn: bool = False) -> int:
    """The qubit of ibm_phoenix under a site. Qubit q of the chip is in row q // 10 and column q % 10."""
    row0, col0, quarter_turn = PLACEMENTS[(patch, basis)]
    x, y = site
    row, col = (row0 + y, col0 - x) if quarter_turn else (row0 + x, col0 + y)
    if half_turn:
        row, col = HALF_TURN[0] - row, HALF_TURN[1] - col
    return CHIP_COLUMNS * row + col


def build(
    kind: str, patch: str, basis: str, rounds: int, qubits: int | None = None
) -> tuple[stim.Circuit, dict[int, int]]:
    """One of the circuits that ran, for any number of rounds, and the chip qubit of each circuit qubit.

    `kind` is "walking", "black" or "white", and `patch` is the size of the strip, such as "7x3". `qubits`
    picks the register. Leave it out for the full register of the walking circuit (50 qubits for 7x3), or
    give the smaller count (41 for 7x3) for the compact static circuit. The compact circuit with the data on
    white is the compact circuit on black, set down on the chip a half turn around, which puts its data on
    the white squares.
    """
    du, dv = (int(n) for n in patch.split("x"))
    strip = Strip(du, dv)
    full, small = len(strip.register(False)), len(strip.register(True))
    if qubits not in (None, full, small):
        raise ValueError(f"a {patch} strip has a register of {full} qubits, or {small} in its compact form")
    if (patch, basis) not in PLACEMENTS:
        raise ValueError(f"no {patch} strip in basis {basis} sat on the chip; memory() builds the circuit alone")
    compact = qubits == small
    if compact and kind == "walking":
        raise ValueError("the walking circuit needs the full register")
    circuit, sites = memory("black" if compact else kind, du, dv, basis, rounds, compact)
    half_turn = compact and kind == "white"
    return circuit, {q: chip_qubit(s, patch, basis, half_turn) for q, s in enumerate(sites)}


# Comparing a built circuit with one that ran.
#
# The gates, their layers and the order of the measurements can be compared as text. The detectors cannot.
# In the circuit files their order within a round came out of an unstable sort, and a few detectors of the
# last round are products of two checks. This module writes one detector per check, in the order of the
# checks. Both lists describe the same parity checks, round by round, and that is what `differences` tests.

ANNOTATIONS = ("DETECTOR", "OBSERVABLE_INCLUDE")


def gates(circuit: stim.Circuit) -> stim.Circuit:
    """The circuit as the chip sees it: everything except the detectors and the logical readout."""
    out = stim.Circuit()
    for op in circuit:
        if op.name not in ANNOTATIONS:
            out.append(op)
    return out


def parities(circuit: stim.Circuit) -> tuple[dict[int, list[int]], int]:
    """The detectors of each round and the logical readout, each as a bit mask over the measurements."""
    by_round, readout, seen = defaultdict(list), 0, 0
    for op in circuit:
        if op.name in ("M", "MR"):
            seen += len(op.targets_copy())
        elif op.name in ANNOTATIONS:
            mask = 0
            for t in op.targets_copy():
                mask ^= 1 << (seen + t.value)
            if op.name == "DETECTOR":
                by_round[int(op.gate_args_copy()[-1])].append(mask)
            else:
                readout ^= mask
    return by_round, readout


def _reduce(basis: dict[int, int], v: int) -> int:
    """What is left of the parity v after the parities in `basis` are taken out of it."""
    while v:
        top = v.bit_length() - 1
        if top not in basis:
            return v
        v ^= basis[top]
    return 0


def _span(vectors) -> dict[int, int]:
    basis = {}
    for v in vectors:
        v = _reduce(basis, v)
        if v:
            basis[v.bit_length() - 1] = v
    return basis


def differences(built: stim.Circuit, ran: stim.Circuit) -> list[str]:
    """What differs between two circuits, beyond the order and the choice of equivalent detectors."""
    if built == ran:
        return []
    found = []
    if gates(built) != gates(ran):
        found.append("the gates or the measurement order differ")
    built_rounds, built_readout = parities(built)
    ran_rounds, ran_readout = parities(ran)
    if sorted(built_rounds) != sorted(ran_rounds):
        found.append("the rounds that carry detectors differ")
    for r in sorted(set(built_rounds) & set(ran_rounds)):
        a, b = _span(built_rounds[r]), _span(ran_rounds[r])
        if not (len(a) == len(built_rounds[r]) == len(b) == len(ran_rounds[r])):
            counts = f"{len(built_rounds[r])} detectors of rank {len(a)}, against {len(ran_rounds[r])} of rank {len(b)}"
            found.append(f"round {r}: {counts}")
        elif any(_reduce(a, v) for v in ran_rounds[r]):
            found.append(f"round {r}: the detectors describe different checks")
    everything = _span(v for r in ran_rounds for v in ran_rounds[r])
    if _reduce(everything, built_readout ^ ran_readout):
        found.append("the logical readout differs by more than a product of detectors")
    return found
