#!/usr/bin/env python3
"""Reproduce every number of the post from the raw shots.

    uv run reproduce.py               # decode all runs, print each number beside its expected value, draw the figures
    uv run reproduce.py --jobs 4      # use 4 processes
    uv run reproduce.py --no-figures  # check the numbers only

The decoding takes most of the time: about a minute and a half on 10 processes. The script exits with an error if a count
of logical errors or a number of the post differs from expected.json. When every number agrees, it draws Figures 1 and 2
of the post from those numbers and writes them to figures/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from walkmem import data, post  # noqa: E402

VALUE_TOLERANCE, ERROR_TOLERANCE = 1e-3, 2e-2  # relative; see "precision" in expected.json


def decode_all(processes: int) -> dict[tuple[str, str], dict]:
    """Decode every run, the long ones first, and say how far along we are."""
    keys = sorted(((r["job"], r["name"]) for r in data.runs()),
                  key=lambda k: -data.run(*k)["rounds"] * data.run(*k)["shots"] * (3 if k in post.WITH_AUTOCOVARIANCE else 1))
    rows, start = {}, time.time()
    print(f"Decoding {len(keys)} runs on {processes} processes.", flush=True)
    with mp.Pool(processes) as pool:
        results = pool.imap_unordered(post.decode, keys)
        while len(rows) < len(keys):
            try:
                row = results.next(timeout=110)
            except mp.TimeoutError:
                print(f"  still decoding; {len(rows)} of {len(keys)} done after {time.time() - start:.0f} s", flush=True)
                continue
            rows[(row["job"], row["name"])] = row
            left = (time.time() - start) / len(rows) * (len(keys) - len(rows))
            eta = dt.datetime.now() + dt.timedelta(seconds=left)
            print(f"  [{len(rows):2d}/{len(keys)}] {row['job']}/{row['name']:22s} {row['errors']:4d} logical errors in "
                  f"{row['shots']} shots | done by about {eta:%H:%M:%S}", flush=True)
    print(f"Decoded in {time.time() - start:.0f} s.\n")
    return rows


def close(got, want, tolerance: float) -> bool:
    """Equal, with a relative tolerance for numbers that are not whole."""
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(close(got[k], want[k], tolerance) for k in want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(close(g, w, tolerance) for g, w in zip(got, want))
    if isinstance(want, float) and isinstance(got, (int, float)):
        return abs(got - want) <= tolerance * abs(want) + 1e-12
    return got == want


def show(value, se) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value)
        return text if len(text) < 60 else text[:57] + "..."
    if se is not None:
        return f"{value:.4g} ± {se:.2g}"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 1), help="number of processes")
    parser.add_argument("--save", type=Path, help="also write the counts and the numbers to this JSON file")
    parser.add_argument("--no-figures", action="store_true", help="do not draw the figures")
    args = parser.parse_args()

    expected = json.loads((HERE / "expected.json").read_text())
    rows = decode_all(args.jobs)
    failures = 0

    counts = {f"{job}/{name}": [row["errors"], row["shots"]] for (job, name), row in rows.items()}
    wrong = sorted(k for k in expected["logical_errors"] if counts.get(k) != expected["logical_errors"][k])
    print(f"Logical errors in each run: {len(counts) - len(wrong)} of {len(counts)} counts equal the expected counts exactly.")
    for k in wrong:
        print(f"  FAIL {k}: got {counts.get(k)}, expected {expected['logical_errors'][k]}")
    failures += len(wrong)

    got = post.numbers(rows)
    print("\nThe numbers of the post (value ± 1 sigma), each beside the expected value:")
    for entry in expected["entries"]:
        mine = got[entry["key"]]
        ok = close(mine["value"], entry["value"], VALUE_TOLERANCE if entry["key"] != "willow_floor" else 1e-2)
        ok = ok and (entry["se"] is None or close(mine["se"], entry["se"], ERROR_TOLERANCE))
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {entry['post']:66s} {show(mine['value'], mine['se']):>18s}   expected {show(entry['value'], entry['se'])}")

    print("\nEvery run of the walking (7,3) circuit at 150 and 250 rounds. The post's \"best run\" is the largest lifetime:")
    for r in got["walking_runs"]["value"]:
        mark = "  <- best run" if (r["job"], r["circuit"]) == post.BEST_RUN else ""
        print(f"  {r['session']:15s} {r['rounds']} rounds, {r['n_shots']} shots: T_L = {r['T_L_us']:.0f} ± {r['T_L_se_us']:.0f} us{mark}")
    longest = max(got["walking_runs"]["value"], key=lambda r: r["T_L_us"])
    if (longest["job"], longest["circuit"]) != post.BEST_RUN:
        failures += 1
        print("  FAIL the best run is not the largest lifetime of this list")

    if args.save:
        args.save.write_text(json.dumps({"counts": counts, "numbers": got}, indent=1) + "\n")
    print(f"\n{'All numbers reproduced.' if not failures else f'{failures} mismatch(es).'}")
    if not failures and not args.no_figures:
        from walkmem import figures  # imported late: the numbers do not need matplotlib

        for path in figures.save(got, HERE / "figures"):
            print(f"  wrote {path.relative_to(HERE)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
