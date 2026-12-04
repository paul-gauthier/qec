#!/usr/bin/env python3
"""Run the experiment of the post again on ibm_phoenix.

    uv run --extra ibm run_on_ibm.py                    # dry run of the default job: no account, nothing is sent
    uv run --extra ibm run_on_ibm.py --smoke            # dry run of one short circuit
    uv run --extra ibm run_on_ibm.py --live --instance NAME      # dry run against today's chip (free, needs an account)
    uv run --extra ibm run_on_ibm.py --submit --instance NAME --max-seconds 12
    uv run --extra ibm run_on_ibm.py --fetch JOB_ID --instance NAME    # read a job that was sent before
    uv run --extra ibm run_on_ibm.py --analyze runs/FOLDER             # decode a saved run

The default job runs the circuits of both figures of the post again on today's chip: the walking circuit at 25, 75,
150, 250 and 350 rounds, and the two static placements at 150 rounds, with 2,000 shots each. It prints the lifetimes
and error rates that the post reports. It draws no figure. IBM bills processor time by the second, so
read the estimate of the dry run before you add --submit. A submission needs your own IBM Quantum account, saved with
QiskitRuntimeService.save_account, and the name of the instance that pays.

Expect other numbers than the post's. The chip drifts from hour to hour, and the post reports our best run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from walkmem import compile, data, ibm  # noqa: E402

RUNS = HERE / "runs"
SAVED_CALIBRATION = "dec1_c"  # the last job of the post; a dry run without an account uses its durations


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one walking circuit of 5 rounds and 100 shots")
    ap.add_argument("--shots", type=int, help="shots for each circuit, in place of the profile's number")
    ap.add_argument("--live", action="store_true", help="dry run against the chip as it is now")
    ap.add_argument("--submit", action="store_true", help="send the job; this is billed")
    ap.add_argument("--instance", help="the IBM instance that pays, by name")
    ap.add_argument("--max-seconds", type=float, help="hard limit on billed seconds, handed to IBM with the job")
    ap.add_argument("--fetch", metavar="JOB_ID", help="wait for a job that was sent before, and save its shots")
    ap.add_argument("--analyze", metavar="FOLDER", type=Path, help="decode a saved run")
    ap.add_argument("--jobs", type=int, default=4, help="processes for --analyze")
    args = ap.parse_args()

    if args.analyze:
        ibm.analyze(args.analyze, args.jobs)
        return 0
    if (args.fetch or args.submit or args.live) and not args.instance:
        sys.exit("Name the IBM instance with --instance. No default is used, so that you know which account pays.")
    if args.fetch:
        found = sorted(RUNS.glob(f"*_{args.fetch}"))
        if not found:
            sys.exit(f"No folder for job {args.fetch} under {RUNS}.")
        ibm.analyze(ibm.fetch(found[-1], args.instance), args.jobs)
        return 0

    items = ibm.plan("smoke" if args.smoke else "default", args.shots)
    if args.submit:
        if args.max_seconds is None:
            sys.exit("Give --max-seconds: the most processor time that this job may be billed.")
        ibm.analyze(ibm.submit(items, args.instance, args.max_seconds, RUNS), args.jobs)
        return 0

    # A dry run: build every circuit, check it, and say what the job should cost. Nothing is sent.
    built = [ibm.circuit_for(item) for item in items]
    if args.live:
        from qiskit_ibm_runtime import QiskitRuntimeService

        backend = QiskitRuntimeService(instance=args.instance).backend(ibm.CHIP)
        calibration = ibm.calibration_now(backend)
    else:
        calibration = data.calibration(SAVED_CALIBRATION)
        backend = compile.offline_backend(calibration)
        print(f"Dry run without an account: durations and error rates are those saved with our job {SAVED_CALIBRATION}.")
    ibm.patch_report(calibration, built)
    billed = ibm.estimate(items, built, backend)
    print(f"\nThe job: {len(items)} circuits on {len(built[0][1])} qubits of {ibm.CHIP}.")
    for kind, label in (("walking", "walking"), ("black", "static, data on black"), ("white", "static, data on white")):
        group = [item for item in items if item["kind"] == kind]
        if group:
            print(f"  {label:22s} rounds {', '.join(str(i['rounds']) for i in group):22s} {group[0]['shots']} shots each, "
                  f"{group[0]['round_time_us']:.3f} us per round, {sum(i['seconds'] for i in group):.3g} s of shots")
    shots_s = sum(item["seconds"] for item in items)
    shortest = ibm.shortest_bill()
    print("Every compiled circuit gives no detection event without noise.")
    print(f"Shots: {shots_s:.3g} s. Expected bill: about {billed:.1f} s of processor time.")
    print(f"  The factor of {ibm.OVERHEAD} between shots and bill is what our own jobs showed, and none of them was billed")
    print(f"  less than {shortest:.0f} s. IBM's billing can change.")
    print("Nothing was sent. To run it: add --submit --instance NAME --max-seconds N, with N above the expected bill.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
