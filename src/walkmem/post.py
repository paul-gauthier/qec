"""Every number of the post, from the decoded runs.

`numbers` returns one entry per key of expected.json. The names follow the post: "black" is the static placement
with data on the black squares, "white" the one with data on the white squares, and "walking" swaps the two every
round. Jobs are named by the Pacific date they ran on: nov30_a to nov30_c and dec1_a to dec1_c.
"""

from __future__ import annotations

import datetime as dt
import math

from . import analysis as an
from . import data
from .decode import decode_run

DEPTHS = (25, 75, 150, 250)
BEST_RUN = ("dec1_c", "walking_7x3_Z_r250")
WALKING_RUNS = [  # every run of the walking (7,3) Z circuit at 150 and 250 rounds
    ("Nov 30 morning", "nov30_a", 150), ("Nov 30 morning", "nov30_a", 250),
    ("Nov 30 evening", "nov30_c", 150), ("Nov 30 evening", "nov30_c", 250),
    ("Dec 1 night", "dec1_a", 150), ("Dec 1 night", "dec1_a", 250),
    ("Dec 1 morning", "dec1_b", 150), ("Dec 1 morning", "dec1_c", 250),
]
PLACEMENT_PAIRS = {  # the two static placements in one job at one depth: (job, black, white)
    "nov30_evening_7x3_r75": ("nov30_c", "black_7x3_Z_r75_41q", "white_7x3_Z_r75_41q"),
    "nov30_evening_7x3_r150": ("nov30_c", "black_7x3_Z_r150_41q", "white_7x3_Z_r150_41q"),
    "dec1_night_7x3_r150": ("dec1_a", "black_7x3_Z_r150_50q", "white_7x3_Z_r150_50q"),
    "dec1_night_5x3_r75": ("dec1_a", "black_5x3_Z_r75_36q", "white_5x3_Z_r75_36q"),
    "dec1_7x3_r150": ("dec1_b", "black_7x3_Z_r150_50q", "white_7x3_Z_r150_50q"),
}
LINK_USE = {  # where to count the CZ gates on the poor link
    "black_7x3_dec1": ("dec1_b", "black_7x3_Z_r150_50q"), "white_7x3_dec1": ("dec1_b", "white_7x3_Z_r150_50q"),
    "walking_7x3": ("dec1_b", "walking_7x3_Z_r150"), "black_7x3_nov30": ("nov30_c", "black_7x3_Z_r150_41q"),
    "white_7x3_nov30_shifted": ("nov30_c", "white_7x3_Z_r150_41q"), "black_5x3_dec1": ("dec1_a", "black_5x3_Z_r75_36q"),
    "white_5x3_dec1": ("dec1_a", "white_5x3_Z_r75_36q"), "black_5x3_nov30": ("nov30_a", "black_5x3_Z_r150_29q"),
    "walking_5x3": ("dec1_c", "walking_5x3_Z_r150"),
}
WITH_AUTOCOVARIANCE = {("dec1_b", "walking_7x3_Z_r150"), ("dec1_b", "black_7x3_Z_r150_50q"), ("dec1_b", "white_7x3_Z_r150_50q"),
                       BEST_RUN, ("dec1_c", "white_7x3_Z_r250_50q")}


def decode(key: tuple[str, str]) -> dict:
    """Decode one run. For the Dec 1 runs of Figure 2 it also gives the lag-10 autocovariance."""
    row = decode_run(data.run(*key), with_grid=key in WITH_AUTOCOVARIANCE)
    if "grid" in row:
        row["cov"], row["cov_se"] = an.autocovariance_with_error(row.pop("grid"))
    return row


def numbers(rows: dict[tuple[str, str], dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}

    def put(key: str, value, se=None) -> None:
        out[key] = {"value": value, "se": se}

    def eps(key: tuple[str, str]) -> tuple[float, float]:
        r = rows[key]
        return an.error_per_round(r["p"], r["p_se"], r["rounds"])

    def series(job: str, pattern: str, depths=DEPTHS) -> list[tuple[str, str]]:
        return [(job, pattern.format(d)) for d in depths]

    def fit(keys: list[tuple[str, str]]) -> dict:
        return an.fit_decay([rows[k]["rounds"] for k in keys], [rows[k]["p"] for k in keys], [rows[k]["shots"] for k in keys])

    def between(job: str, pattern: str, r1: int, r2: int) -> tuple[float, float]:
        a, b = rows[(job, pattern.format(r1))], rows[(job, pattern.format(r2))]
        return an.error_between(a["p"], a["p_se"], r1, b["p"], b["p_se"], r2)

    def percent(pair: tuple[float, float]) -> tuple[float, float]:
        return 100.0 * pair[0], 100.0 * pair[1]

    # The best physical qubit.
    census = {q: t for q, t in an.census_t2().items() if t[0] < 1500}
    t2 = max(census.values())
    put("best_T2_cpmg_us", *t2)

    # The best run: one depth, 250 rounds, on Dec 1.
    best = rows[BEST_RUN]
    t_best = an.lifetime(*eps(BEST_RUN), best["round_time_us"])
    put("best_run_T_L_us", *t_best)
    put("best_run_Z_L", 1.0 - 2.0 * best["p"], 2.0 * best["p_se"])
    put("best_run_rounds", best["rounds"])
    put("best_run_time_us", best["rounds"] * best["round_time_us"])
    put("best_run_over_best_T2", *an.ratio(*t_best, *t2))

    # The longest run: five depths on Nov 30, out to 350 rounds, and the same in the X orientation.
    long_keys = series("nov30_a", "walking_7x3_Z_r{}") + [("nov30_b", "walking_7x3_Z_r350")]
    long_fit = fit(long_keys)
    round_time = rows[long_keys[0]]["round_time_us"]
    longest = max(rows[k]["rounds"] for k in long_keys)
    put("longest_run_rounds", longest)
    put("longest_run_depths", [rows[k]["rounds"] for k in long_keys])
    put("longest_run_time_us", longest * rows[long_keys[-1]]["round_time_us"])
    put("round_time_us", round_time)
    put("longest_run_eps_pct", *percent((long_fit["eps"], long_fit["eps_se"])))
    put("longest_run_fit_A", long_fit["A"])
    put("longest_run_T_L_us", *an.lifetime(long_fit["eps"], long_fit["eps_se"], round_time))
    for k in long_keys:
        put(f"fig1_Z_L_R{rows[k]['rounds']}", 1.0 - 2.0 * rows[k]["p"], 2.0 * rows[k]["p_se"])
    x_keys = series("nov30_b", "walking_3x7_X_r{}", (*DEPTHS, 350))
    x_fit = fit(x_keys)
    t_x = an.lifetime(x_fit["eps"], x_fit["eps_se"], rows[x_keys[0]]["round_time_us"])
    put("x_T_L_us", *t_x)
    put("x_T_L_over_best_T2", *an.ratio(*t_x, *t2))

    # Lambda: the factor by which distance 7 has a lower error per round than distance 5.
    def lam(small: dict, large: dict) -> tuple[float, float]:
        return an.ratio(small["eps"], small["eps_se"], large["eps"], large["eps_se"])

    put("lambda_walk_Z_nov30", *lam(fit(series("nov30_a", "walking_5x3_Z_r{}")), fit(series("nov30_a", "walking_7x3_Z_r{}"))))
    put("lambda_walk_X_nov30", *lam(fit(series("nov30_b", "walking_3x5_X_r{}")), x_fit))
    put("lambda_walk_Z_dec1", *an.ratio(*eps(("dec1_c", "walking_5x3_Z_r150")), *eps(BEST_RUN)))
    put("lambda_static_black_Z_nov30", *lam(fit(series("nov30_a", "black_5x3_Z_r{}_29q")), fit(series("nov30_a", "black_7x3_Z_r{}_41q"))))
    for basis, job, d7, d5 in (("Z", "nov30_a", "walking_7x3_Z_r{}", "walking_5x3_Z_r{}"), ("X", "nov30_b", "walking_3x7_X_r{}", "walking_3x5_X_r{}")):
        for r1, r2 in ((150, 250), (75, 250)):
            put(f"lambda_walk_{basis}_between_R{r1}_R{r2}", *an.ratio(*between(job, d5, r1, r2), *between(job, d7, r1, r2)))

    # The two static placements, and the bad one early and late in a run.
    for name, (job, black, white) in PLACEMENT_PAIRS.items():
        put(f"placement_ratio_{name}", *an.ratio(*eps((job, black)), *eps((job, white))))
    early = between("nov30_c", "black_7x3_Z_r{}_41q", 5, 15)
    late = between("nov30_c", "black_7x3_Z_r{}_41q", 75, 250)
    put("black_eps_R5_R15_pct", *percent(early))
    put("black_eps_R75_R250_pct", *percent(late))
    put("black_rise_R75_R250_over_R5_R15", *an.ratio(*late, *early))

    # Dec 1: walking against the good placement, and the errors that linger.
    for depth, job in ((150, "dec1_b"), (250, "dec1_c")):
        walk, white = rows[(job, f"walking_7x3_Z_r{depth}")], rows[(job, f"white_7x3_Z_r{depth}_50q")]
        put(f"dec1_walk_eps_R{depth}_pct", *percent(eps((job, f"walking_7x3_Z_r{depth}"))))
        put(f"dec1_white_eps_R{depth}_pct", *percent(eps((job, f"white_7x3_Z_r{depth}_50q"))))
        put(f"dec1_cov10_walk_R{depth}", walk["cov"], walk["cov_se"])
        put(f"dec1_cov10_white_R{depth}", white["cov"], white["cov_se"])
        put(f"dec1_cov10_white_over_walk_R{depth}", *an.ratio(white["cov"], white["cov_se"], walk["cov"], walk["cov_se"]))
    black = ("dec1_b", "black_7x3_Z_r150_50q")
    put("dec1_black_eps_R150_pct", *percent(eps(black)))
    put("dec1_cov10_black_R150", rows[black]["cov"], rows[black]["cov_se"])

    # "My best run": the runs it is the best of.
    walking = []
    for session, job, depth in WALKING_RUNS:
        key = (job, f"walking_7x3_Z_r{depth}")
        e, t = percent(eps(key)), an.lifetime(*eps(key), rows[key]["round_time_us"])
        walking.append({"session": session, "job": job, "circuit": key[1], "rounds": depth, "n_shots": rows[key]["shots"],
                        "eps_pct": e[0], "eps_pct_se": e[1], "T_L_us": t[0], "T_L_se_us": t[1]})
    put("walking_runs", walking)
    counts = sorted({r["shots"] for r in rows.values()})
    put("shots_per_circuit", {"min": counts[0], "max": counts[-1], "all": counts})

    out.update(circuit_and_chip_numbers())
    put("willow_floor", *an.willow_floor())
    return out


def circuit_and_chip_numbers() -> dict[str, dict]:
    """Numbers that need no decoding: facts of the circuits, the chip map, the calibration and the job ledger."""
    out: dict[str, dict] = {}
    lay = data.layout()
    facts = {label: an.circuit_facts(data.circuit(data.run(*key)), data.chip_qubits(data.run(*key)), tuple(lay["poor_link"]))
             for label, key in LINK_USE.items()}
    walk, black, white = facts["walking_7x3"], facts["black_7x3_dec1"], facts["white_7x3_dec1"]
    out["n_patch_qubits"] = walk["qubits"]
    out["walking_cz_layers_per_round"] = walk["cz_layers_per_round"]
    out["static_cz_layers_per_round"] = sorted(set(black["cz_layers_per_round"]) | set(white["cz_layers_per_round"]))
    out["max_cz_on_a_measure_qubit"] = {k: f["most_cz_on_a_measured_qubit"] for k, f in (("walking", walk), ("black", black), ("white", white))}
    out["walking_longest_gap_between_resets"] = walk["longest_gap_between_resets"]
    out["poor_link_use"] = {label: {"rounds": f["rounds"], "rounds_with_a_cz_on_the_link": f["rounds_with_a_cz_on_the_link"],
                                    "circuit": LINK_USE[label][1], "job": LINK_USE[label][0]} for label, f in facts.items()}

    link = "-".join(str(q) for q in lay["poor_link"])
    out["poor_link_cz_error_by_job"] = {
        job: {k: data.calibration(job)["prior"]["links"][link].get(k) for k in ("live_cz_est", "cz_error")} for job in data.manifest()["jobs"]}
    out["chip_qubits"] = lay["qubits"]
    out["chip_grid"] = [lay["rows"], lay["columns"]]
    # The patch is named by its two distances: 7 against bit flips and 3 against phase flips when it stores |0>.
    out["patch_size"] = [int(d) for d in data.run(*BEST_RUN)["patch"].split("x")]
    out["distances_compared"] = sorted(int(data.run(job, name)["patch"][0]) for job, name in (("nov30_a", "walking_5x3_Z_r25"), BEST_RUN))
    out["fig2_rounds"] = data.run("dec1_b", "walking_7x3_Z_r150")["rounds"]
    # The days of the runs, in Pacific standard time (UTC - 8), which is how the jobs are named.
    pacific = dt.timedelta(hours=-8)
    out["run_dates"] = sorted({(dt.datetime.fromisoformat(job["submitted_utc"].replace("Z", "+00:00")) + pacific).date().isoformat()
                               for job in data.manifest()["jobs"].values()})
    bad_links: dict[int, int] = {}
    for info in data.calibration("dec1_b")["prior"]["links"].values():
        if (info.get("cz_error") or 0.0) > 0.10:
            for q in (info["u"], info["v"]):
                bad_links[q] = bad_links.get(q, 0) + 1
    out["defective_qubits"] = sorted(q for q, n in bad_links.items() if n >= 2)

    # The spend of the whole project, also on the jobs that this repository does not hold.
    out["cost_usd"] = round(math.fsum(float(job["charge_usd"]) for job in data.job_ledger()), 2)
    return {k: {"value": v, "se": None} for k, v in out.items()}
