#!/usr/bin/env python3
"""Build the circuits from code, and compare them with the files that ran.

    uv run make_circuits.py --check       # build each circuit of data/circuits and compare it with its file
    uv run make_circuits.py --out DIR     # write the built circuits to DIR, under the same names

The generator is src/walkmem/circuits.py. For each of the 35 files it must give the same gates in the same
layers, the same order of measurements and the same placement on the chip. The detectors must describe the
same checks in every round, and the logical readout may differ only by a product of detectors.

The detectors are not the same line by line. In the files, their order within a round came out of an
unstable sort, and a few detectors of the last round are products of two checks. The generator writes one
detector per check, in the order of the checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from walkmem import circuits, data  # noqa: E402


def files() -> list[tuple[str, dict, dict]]:
    """Each circuit file with its manifest entry and one run that used it."""
    listed = data.manifest()["circuit_files"]
    first_run = {}
    for run in data.runs():
        first_run.setdefault(run["circuit"], run)
    return [(name, listed[name], first_run[name]) for name in sorted(listed)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare each built circuit with its file (the default)")
    ap.add_argument("--out", type=Path, help="write the built circuits to this directory")
    args = ap.parse_args()

    wrong = identical = 0
    for name, entry, run in files():
        built, chip = circuits.build(run["kind"], run["patch"], run["basis"], run["rounds"], entry["qubits"])
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            built.to_file(str(args.out / Path(name).name))
        if args.check or not args.out:
            ran = data.circuit(run)
            found = circuits.differences(built, ran)
            if [chip[q] for q in range(len(chip))] != entry["chip_qubits"]:
                found.append("the placement on the chip differs")
            identical += built == ran
            wrong += bool(found)
            what = f"{Path(name).name:28s} {run['rounds']:3d} rounds, {entry['qubits']} qubits"
            print(("FAIL " + what + ": " + "; ".join(found)) if found else ("ok   " + what))
    if args.out:
        print(f"Wrote {len(files())} circuits to {args.out}/")
    if args.check or not args.out:
        total = len(files())
        print(f"{total - wrong} of {total} circuits have the gates, the measurement order and the checks of their files.")
        print(f"{identical} of them are the same line by line.")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
