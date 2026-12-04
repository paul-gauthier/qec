"""From counts of logical errors to the quantities in the post.

A memory run of R rounds ends with the wrong logical value with probability p. If each round flips the logical
qubit with probability eps, then <Z_L> = 1 - 2p = (1 - 2 eps)^R. The logical lifetime T_L is the time for <Z_L> to
fall to 1/e: T_L = -t_round / ln(1 - 2 eps). Every function that returns a pair returns (value, 1 sigma error).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import stim
from scipy.optimize import curve_fit, linear_sum_assignment

from . import data


def error_per_round(p: float, p_se: float, rounds: int) -> tuple[float, float]:
    """eps from one depth, assuming the decay starts at <Z_L> = 1."""
    s = 1.0 - 2.0 * p
    return 0.5 * (1.0 - s ** (1.0 / rounds)), (s ** (1.0 / rounds - 1.0)) / rounds * p_se


def lifetime(eps: float, eps_se: float, round_time_us: float) -> tuple[float, float]:
    """T_L in microseconds, from the error per round and the duration of a round."""
    s = 1.0 - 2.0 * eps
    return -round_time_us / math.log(s), 2.0 * round_time_us / (s * math.log(s) ** 2) * eps_se


def ratio(a: float, a_se: float, b: float, b_se: float) -> tuple[float, float]:
    return a / b, a / b * math.hypot(a_se / a, b_se / b)


def error_between(p1: float, se1: float, r1: int, p2: float, se2: float, r2: int) -> tuple[float, float]:
    """eps between two depths of the same circuit. It needs no assumption about how the decay starts."""
    q1, q2 = 1.0 - 2.0 * p1, 1.0 - 2.0 * p2
    step = (q2 / q1) ** (1.0 / (r2 - r1))
    return 0.5 * (1.0 - step), 0.5 * step * math.hypot(2.0 * se1 / q1, 2.0 * se2 / q2) / (r2 - r1)


def fit_decay(rounds: list[int], p: list[float], shots: list[int], resamples: int = 2000, seed: int = 7) -> dict:
    """Fit 1 - 2p = A (1 - 2 eps)^R to several depths. The error of eps comes from resampling the counts."""
    r, p_arr, n = np.array(rounds, dtype=float), np.array(p, dtype=float), np.array(shots, dtype=int)
    bounds = ([0.5, 1e-5], [1.05, 0.25])

    def model(x: np.ndarray, a: float, eps: float) -> np.ndarray:
        return a * np.power(np.clip(1.0 - 2.0 * eps, 1e-4, 1.0), x)

    def sigma(q: np.ndarray) -> np.ndarray:
        return 2.0 * np.sqrt(np.maximum(q * (1.0 - q), 1e-6) / n)

    best, _ = curve_fit(model, r, 1.0 - 2.0 * p_arr, p0=[0.99, 0.002], sigma=sigma(p_arr), bounds=bounds)
    rng = np.random.default_rng(seed)
    again = []
    for _ in range(resamples):
        q = rng.binomial(n, np.clip(p_arr, 1e-4, 0.499)) / n
        try:
            again.append(float(curve_fit(model, r, 1.0 - 2.0 * q, p0=best, sigma=sigma(q), bounds=bounds, maxfev=2000)[0][1]))
        except Exception:  # a resample that the fit cannot handle is left out
            pass
    return {"A": float(best[0]), "eps": float(best[1]), "eps_se": float(np.std(again))}


def detector_grid(circuit: stim.Circuit, model: stim.DetectorErrorModel, events: np.ndarray) -> np.ndarray:
    """Detection events as an array [shot, round, check], with each check in the same column in every round.

    Detectors of consecutive rounds are paired by the strongest link between them in the error model, which is
    the mechanism that fires the same check twice. The first and the last round are left out.
    """
    coords = circuit.get_detector_coordinates()
    n_det = circuit.num_detectors
    rnd = [int(round(coords[d][-1])) for d in range(n_det)]
    last = max(rnd)
    in_round: dict[int, list[int]] = defaultdict(list)
    for d in range(n_det):
        in_round[rnd[d]].append(d)
    link: dict[tuple[int, int], float] = defaultdict(float)
    for inst in model.flattened():
        targets = inst.targets_copy() if inst.type == "error" else []
        dets = [t.val for t in targets if t.is_relative_detector_id()]
        if len(dets) == 2 and not any(t.is_separator() for t in targets):
            key = (min(dets), max(dets))
            link[key] = max(link[key], float(inst.args_copy()[0]))
    bulk = [t for t in range(1, last) if in_round[t]]
    width = max(len(in_round[t]) for t in bulk)
    column = np.full(n_det, -1, dtype=np.int32)
    for c, d in enumerate(in_round[bulk[0]]):
        column[d] = c
    for t in range(bulk[0], last):
        here, nxt = in_round[t], in_round[t + 1]
        if not here or not nxt:
            continue
        cost = np.zeros((len(nxt), width))
        for i, d2 in enumerate(nxt):
            for d1 in here:
                p = link.get((min(d1, d2), max(d1, d2)), 0.0)
                if column[d1] >= 0 and p > 0:
                    cost[i, column[d1]] -= math.log(1.0 + 1e4 * p)
        for i, c in zip(*linear_sum_assignment(cost)):
            column[nxt[i]] = int(c)
    grid = np.zeros((events.shape[0], last - 1, width), dtype=np.float32)
    for t in range(1, last):
        for d in in_round[t]:
            if 0 <= column[d] < width:
                grid[:, t - 1, column[d]] = events[:, d]
    return grid


def autocovariance(grid: np.ndarray, lag: int = 10) -> float:
    """Covariance of a check's detection events `lag` rounds apart, averaged over checks and rounds.

    Independent errors give zero. An error that lingers, such as a leaked qubit, makes the same check fire again
    and again, and gives a positive value. The first rounds are skipped, and each check and round is centered on
    its own mean so that a noisy check does not count as a correlation.
    """
    steady = grid[:, min(25, grid.shape[1] // 4):, :]
    centered = steady - steady.mean(axis=0, keepdims=True)
    return float(np.mean(centered[:, :-lag, :] * centered[:, lag:, :]))


def autocovariance_with_error(grid: np.ndarray, lag: int = 10, resamples: int = 200, seed: int = 20261203) -> tuple[float, float]:
    """The autocovariance, with an error from resampling the shots."""
    rng = np.random.default_rng(seed)
    n = grid.shape[0]
    again = [autocovariance(grid[rng.integers(0, n, n)], lag) for _ in range(resamples)]
    return autocovariance(grid, lag), float(np.std(again, ddof=1))


def census_t2() -> dict[int, tuple[float, float]]:
    """T2 with CPMG of every working qubit of the chip, in microseconds, from the census of Nov 30.

    Each census circuit drives the qubits of one checkerboard color, so no qubit echoes next to a driven neighbor.
    A qubit that kept its phase reads 0. The contrast, scaled by the qubit's readout, decays as exp(-t / T2); the
    fit is a straight line through the logarithm of the points above 0.05.
    """
    qubits, circuits = data.census()
    read = {c["prepared"]: ones for c, ones in circuits if c["kind"] == "readout"}
    decays: dict[float, dict[int, float]] = defaultdict(dict)
    for c, ones in circuits:
        if c["kind"] == "t2_cpmg":
            for i, q in enumerate(qubits):
                if (q // 10 + q % 10) % 2 == (0 if c["driven"] == "even" else 1):
                    decays[c["delay_us"]][q] = float(ones[i])
    out = {}
    for i, q in enumerate(qubits):
        p0, p1 = float(read["0"][i]), float(read["1"][i])
        points = [(t, (p0 + p1 - 2.0 * decays[t][q]) / max(0.2, p1 - p0)) for t in sorted(decays)]
        t = np.array([x for x, y in points if y > 0.05])
        log_y = np.log(np.array([y for _, y in points if y > 0.05]))
        if len(t) < 2:
            continue
        spread = float(np.sum((t - t.mean()) ** 2))
        slope = float(np.sum((t - t.mean()) * (log_y - log_y.mean())) / spread)
        if slope >= -1e-6:
            continue
        resid = log_y - (log_y.mean() + slope * (t - t.mean()))
        slope_se = math.sqrt(float(np.sum(resid**2)) / max(1, len(t) - 2) / spread) if len(t) > 2 else 0.0
        out[q] = (-1.0 / slope, slope_se / slope**2)
    return out


def circuit_facts(circuit: stim.Circuit, chip_qubits: list[int], link: tuple[int, int]) -> dict:
    """What the post says about the circuits, read from the circuit itself. A round ends at a measure-and-reset."""
    rounds, cz_layers, layer_has_cz, on_link, per_qubit = [], 0, False, 0, Counter()
    resets: dict[int, list[int]] = defaultdict(list)
    for inst in circuit.flattened():
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if inst.name in ("TICK", "MR"):
            cz_layers, layer_has_cz = cz_layers + layer_has_cz, False
        if inst.name == "CZ":
            layer_has_cz = True
            per_qubit.update(qs)
            on_link += sum(tuple(sorted((chip_qubits[a], chip_qubits[b]))) == tuple(link) for a, b in zip(qs[::2], qs[1::2]))
        elif inst.name == "R":
            for q in qs:
                resets[q].append(0)
        elif inst.name == "MR":
            rounds.append({"cz_layers": cz_layers, "on_link": on_link, "most_cz": max(per_qubit[q] for q in qs)})
            for q in qs:
                resets[q].append(len(rounds))
            cz_layers, on_link, per_qubit = 0, 0, Counter()
    gaps = [max([b - a for a, b in zip(r, r[1:])] + [len(rounds) - r[-1]]) for r in resets.values()]
    return {
        "rounds": len(rounds),
        "qubits": circuit.num_qubits,
        "cz_layers_per_round": sorted({r["cz_layers"] for r in rounds}),
        "most_cz_on_a_measured_qubit": max(r["most_cz"] for r in rounds[len(rounds) // 2 :][:2]),
        "longest_gap_between_resets": max(gaps),
        "rounds_with_a_cz_on_the_link": sum(1 for r in rounds if r["on_link"]),
    }


def willow_floor() -> tuple[float, float]:
    """The least that Google's Willow processor scores on the post's measure, from published numbers only.

    The measure is the logical lifetime in one basis over the best T2 with CPMG on the chip. Acharya et al.
    (arXiv:2408.13687) give the distance-7 error per cycle in the Z basis, 0.130(4)% (Table S5), and a cycle of
    1.1 us. They do not publish T2 per qubit, but they give the best "effective lifetime" 3 / (1/T1 + 2/T2) on the
    chip as 119(13) us. Since T2 <= 2 T1, that quantity is at least 3/4 of T2, so no qubit has T2 above 4/3 of it.
    """
    t_logical, t_logical_se = lifetime(0.00130, 0.00004, 1.1)
    return ratio(t_logical, t_logical_se, 4.0 / 3.0 * 119.0, 4.0 / 3.0 * 13.0)
