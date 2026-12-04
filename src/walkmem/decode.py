"""The decoder: from the measurement record of a run to its count of logical errors.

It works in four steps, the same for every run in the repository.

1. Turn the measurement record into detection events and the logical readout (Stim does this from the circuit).
2. Build a prior. Add the chip's calibrated noise to the circuit, with every error rate scaled up by 1.5, and ask
   Stim for the detector error model: the list of independent error mechanisms and the detectors each one flips.
3. Fit the prior to the data. The calibration misses leakage and drift, so the probability of each mechanism is
   re-estimated from how often its detectors fire together, pooled over the rounds of the run.
4. Decode with minimum-weight perfect matching (PyMatching, with its two-pass correlated matching).

Steps 3 and 4 use a 5-fold split: the weights that decode a shot are fitted on the other four fifths of the shots,
so no shot is decoded with weights that have seen it.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pymatching
import stim

from . import data

NOISE_SCALE = 1.5  # every calibrated error rate is multiplied by this in the prior
SHRINK = 0.15  # the fitted probabilities are pulled this far back toward the prior
FOLDS = 5
SEED = 42  # of the shuffle that makes the folds
CZ_LAYER_US = 0.068  # idle time of a qubit that sits out a layer of CZ gates


class ChipNoise:
    """Error rates of the qubits and links that one circuit uses, from the calibration saved with its job."""

    def __init__(self, calibration: dict, chip_qubits: list[int], scale: float = NOISE_SCALE):
        prior = calibration["prior"]
        self.qubits, self.links, self.where, self.scale = prior["qubits"], prior["links"], chip_qubits, scale
        self.readout_us = prior["measure_reset_2_ns_median"] / 1000.0

    def cz(self, a: int, b: int) -> float:
        """Depolarizing probability of a CZ gate. Our own estimate of the link is used where we have one."""
        pa, pb = self.where[a], self.where[b]
        link = self.links.get(f"{min(pa, pb)}-{max(pa, pb)}") or {}
        if link.get("live_cz_est") is not None:
            raw = min(0.05, max(0.001, float(link["live_cz_est"])))
        elif link.get("cz_error") is None or float(link["cz_error"]) > 0.25:
            raw = 0.05
        else:
            raw = link["cz_error"]
        return min(0.75, raw * self.scale)

    def readout(self, q: int) -> float:
        """Probability that a measurement reports the wrong value."""
        info = self.qubits[str(self.where[q])]
        if info.get("live_ro_err") is not None:
            raw = min(0.25, max(0.002, float(info["live_ro_err"])))
        elif info["measure_2_error"] is not None:
            raw = info["measure_2_error"]
        else:
            raw = info["readout_error"] or 0.01
        return min(0.49, raw * self.scale)

    def gate(self, q: int) -> float:
        """Depolarizing probability of a single-qubit gate."""
        return min(0.75, (self.qubits[str(self.where[q])]["sx_error"] or 0.001) * self.scale)

    def idle(self, q: int, microseconds: float) -> list[float]:
        """Pauli X, Y and Z probabilities of a qubit that waits: T1 decay and dephasing, twirled."""
        info = self.qubits[str(self.where[q])]
        t1, t2 = (info["t1_us"] or 50.0) / self.scale, (info["t2_us"] or 40.0) / self.scale
        decay, dephase = 1.0 - math.exp(-microseconds / t1), 1.0 - math.exp(-microseconds / t2)
        return [0.25 * decay, 0.25 * decay, max(0.0, 0.5 * dephase - 0.25 * decay)]


def noisy_circuit(circuit: stim.Circuit, noise: ChipNoise) -> stim.Circuit:
    """The circuit with the chip's noise added after each gate, reset and layer."""
    layers: list[list[stim.CircuitInstruction]] = [[]]
    for inst in circuit.flattened():
        if inst.name == "TICK":
            layers.append([])
        else:
            layers[-1].append(inst)
    everyone = range(circuit.num_qubits)
    out = stim.Circuit()
    for i, layer in enumerate(layers):
        if i > 0:
            out.append("TICK")
        in_cz: set[int] = set()
        measured: set[int] = set()
        for inst in layer:
            qs = [t.value for t in inst.targets_copy()]
            if inst.name == "CZ":
                in_cz.update(qs)
                out.append(inst)
                for a, b in zip(qs[::2], qs[1::2]):
                    out.append("DEPOLARIZE2", [a, b], noise.cz(a, b))
            elif inst.name in ("M", "MR"):
                measured.update(qs)
                for q in qs:
                    out.append(inst.name, [q], noise.readout(q))
                    if inst.name == "MR":  # the reset half can leave the qubit in 1
                        out.append("X_ERROR", [q], min(0.49, 0.5 * noise.readout(q)))
            elif inst.name == "R":
                out.append(inst)
                for q in qs:
                    out.append("X_ERROR", [q], min(0.49, 0.5 * noise.readout(q)))
            elif inst.name == "H":
                out.append(inst)
                for q in qs:
                    out.append("DEPOLARIZE1", [q], noise.gate(q))
            elif inst.name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"):
                out.append(inst)
            else:
                raise ValueError(f"no noise rule for {inst.name}")
        # Qubits that wait while others are read out, or while others run a CZ.
        if measured and i < len(layers) - 1:
            for q in everyone:
                if q not in measured:
                    out.append("PAULI_CHANNEL_1", [q], noise.idle(q, noise.readout_us))
        elif in_cz:
            for q in everyone:
                if q not in in_cz:
                    out.append("PAULI_CHANNEL_1", [q], noise.idle(q, CZ_LAYER_US))
    return out


def prior_error_model(circuit: stim.Circuit, noise: ChipNoise) -> stim.DetectorErrorModel:
    return noisy_circuit(circuit, noise).detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True, ignore_decomposition_failures=True
    )


def pair_probabilities(events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How often each detector fires, and the probability of an error that flips each pair of detectors.

    If one mechanism of probability p flips detectors i and j, and everything else is independent of it, then
    p = 1/2 - 1/2 sqrt(1 - 4 cov(i, j) / (1 - 2<i> - 2<j> + 4<ij>)). This inverts the measured covariance.
    """
    x = events.astype(np.float64)
    mean = x.mean(axis=0)
    both = (x.T @ x) / x.shape[0]
    cov = both - np.outer(mean, mean)
    denom = 1.0 - 2.0 * mean[:, None] - 2.0 * mean[None, :] + 4.0 * both
    denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    p = np.where(cov > 0.0, 0.5 - 0.5 * np.sqrt(np.clip(1.0 - 4.0 * cov / denom, 0.0, 1.0)), 1e-5)
    np.fill_diagonal(p, 0.0)
    return mean, p


def _firing_rate(rate: float, p: float) -> float:
    """Rate at which a detector fires after one more independent mechanism of probability p is added."""
    return rate * (1.0 - p) + (1.0 - rate) * p


def fit_error_model(
    prior: stim.DetectorErrorModel, coords: dict[int, list[float]], events: np.ndarray, period: int, shrink: float = SHRINK
) -> stim.DetectorErrorModel:
    """Re-estimate the probability of every mechanism of the prior from the detection events.

    `coords` gives each detector its place and its round. `period` is the number of rounds after which the circuit
    repeats: 1 for a static circuit, 2 for a walking one. Three kinds of mechanism get three rules.

    - It flips two detectors: use the measured pair probability, averaged over all rounds in which the same pair
      of places occurs (the first and last rounds are left out of the average, and keep their own value).
    - It flips one detector: scale it so that the detector fires as often as measured, once the pair mechanisms
      are accounted for.
    - Anything else (three or more detectors, or a mechanism that Stim split into parts): scale it by how much
      more often its detectors fire than the prior says.
    """
    mean, pair_p = pair_probabilities(events)
    flat = prior.flattened()
    last_round = max(int(round(c[-1])) for c in coords.values())
    place = {d: tuple(int(round(v * 2)) for v in c[:-1]) for d, c in coords.items()}
    rnd = {d: int(round(c[-1])) for d, c in coords.items()}

    mechanisms = []  # (prior probability, split into parts?, detectors)
    pooled: dict[tuple, list[float]] = defaultdict(list)
    pool_of: dict[tuple[int, int], tuple | None] = {}
    for inst in flat:
        if inst.type != "error":
            continue
        targets = inst.targets_copy()
        split = any(t.is_separator() for t in targets)
        dets = [t.val for t in targets if t.is_relative_detector_id()]
        mechanisms.append((float(inst.args_copy()[0]), split, dets))
        if not split and len(dets) == 2:
            i, j = sorted(dets)
            if 1 <= rnd[i] <= last_round - 1 and 1 <= rnd[j] <= last_round - 1:
                first, second = (i, j) if (rnd[i], place[i]) <= (rnd[j], place[j]) else (j, i)
                key = (place[first], place[second], rnd[second] - rnd[first], rnd[first] % period)
                pool_of[(i, j)] = key
                pooled[key].append(float(pair_p[i, j]))
            else:
                pool_of[(i, j)] = None
    pool_mean = {k: float(np.mean(v)) for k, v in pooled.items()}

    # The rate at which the prior says each detector fires, and the new probability of each pair mechanism.
    prior_rate = np.zeros(events.shape[1])
    new_pair: dict[tuple[int, int], float] = {}
    for p0, split, dets in mechanisms:
        for d in set(dets):
            prior_rate[d] = _firing_rate(prior_rate[d], p0)
        if not split and len(dets) == 2:
            i, j = sorted(dets)
            key = pool_of.get((i, j))
            measured = pool_mean[key] if key is not None else float(pair_p[i, j])
            measured = float(np.clip(measured, p0 * 0.1, min(0.35, p0 * 6.0)))  # stay within sight of the prior
            new_pair[(i, j)] = float(np.clip((1.0 - shrink) * measured + shrink * p0, 1e-5, 0.40))

    # New probabilities for the pair and many-detector mechanisms, and the firing rate that they explain.
    new_p: list[float] = []
    explained = np.zeros(events.shape[1])
    single_total = np.zeros(events.shape[1])
    for p0, split, dets in mechanisms:
        if not split and len(dets) == 2:
            p = new_pair[tuple(sorted(dets))]
        elif not split and len(dets) == 1:
            single_total[dets[0]] += p0
            new_p.append(p0)
            continue
        else:
            excess = [max(0.25, min(4.0, (mean[d] + 1e-4) / (prior_rate[d] + 1e-4))) for d in sorted(set(dets))]
            p = float(np.clip(p0 * float(np.exp(np.mean(np.log(excess)))), 1e-5, 0.40))
        new_p.append(p)
        for d in set(dets):
            explained[d] = _firing_rate(explained[d], p)

    # Single-detector mechanisms: take the larger of two estimates of how much to scale them.
    out = stim.DetectorErrorModel()
    k = 0
    for inst in flat:
        if inst.type != "error":
            out.append(inst)
            continue
        p0, split, dets = mechanisms[k]
        p = new_p[k]
        if not split and len(dets) == 1:
            d = dets[0]
            by_rate = float(np.clip((mean[d] + 1e-4) / (prior_rate[d] + 1e-4), 0.25, 4.0))
            left_over = max(1e-4, (mean[d] - explained[d]) / max(0.1, 1.0 - 2.0 * explained[d]))
            by_left_over = float(np.clip(left_over / max(1e-5, single_total[d]), 0.15, 5.0))
            p = float(np.clip(((1.0 - shrink) * max(by_rate, by_left_over) + shrink) * p0, 1e-5, 0.40))
        out.append("error", p, inst.targets_copy())
        k += 1
    return out


def _match(model: stim.DetectorErrorModel, events: np.ndarray) -> np.ndarray:
    """The decoder's guess of the logical flip, for each shot."""
    matcher = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
    return matcher.decode_batch(events, enable_correlations=True)[:, 0]


def count_logical_errors(
    prior: stim.DetectorErrorModel, coords: dict[int, list[float]], events: np.ndarray, flips: np.ndarray, period: int
) -> int:
    """Shots in which the decoder's guess of the logical flip is wrong, with weights fitted on the other folds."""
    n = len(events)
    order = np.random.default_rng(SEED).permutation(n)
    size = n // FOLDS
    wrong = 0
    for fold in range(FOLDS):
        held_out = np.zeros(n, dtype=bool)
        held_out[order[fold * size : (fold + 1) * size if fold < FOLDS - 1 else n]] = True
        model = fit_error_model(prior, coords, events[~held_out], period)
        wrong += int(np.sum(_match(model, events[held_out]) != flips[held_out]))
    return wrong


def decode_run(a_run: dict, with_grid: bool = False) -> dict:
    """Decode one run of the repository. Returns its count of logical errors, and what the analysis needs."""
    from .analysis import detector_grid

    circuit = data.circuit(a_run)
    events, flips = circuit.compile_m2d_converter().convert(measurements=data.shots(a_run), separate_observables=True)
    prior = prior_error_model(circuit, ChipNoise(data.calibration(a_run["job"]), data.chip_qubits(a_run)))
    wrong = count_logical_errors(prior, circuit.get_detector_coordinates(), events, flips[:, 0], a_run["weights_period"])
    n = len(events)
    p = wrong / n
    out = {"job": a_run["job"], "name": a_run["name"], "rounds": a_run["rounds"], "shots": n, "errors": wrong,
           "p": p, "p_se": math.sqrt(max(p * (1.0 - p), 1e-12) / n), "round_time_us": a_run["round_time_us"]}
    if with_grid:
        out["grid"] = detector_grid(circuit, prior, events)
    return out
