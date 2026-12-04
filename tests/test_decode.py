"""The decoder gives the right answer where the answer is known.

Each test samples shots from a noise model that we choose, on a small circuit of the repository (the static
distance-5 patch, 25 rounds), so that nothing here depends on what the chip did.
"""

from collections import defaultdict

import numpy as np
import pymatching
import pytest

from walkmem import data, decode

SHOTS = 6000


def flat_calibration(circuit, chip_qubits, bad_qubit=None) -> dict:
    """The same error rates on every qubit and link, except for a ten times worse readout on `bad_qubit`."""
    qubits = {str(q): {"t1_us": 200.0, "t2_us": 200.0, "sx_error": 3e-4, "measure_2_error": 0.005, "readout_error": 0.005}
              for q in chip_qubits}
    if bad_qubit is not None:
        qubits[str(chip_qubits[bad_qubit])]["measure_2_error"] = 0.05
    links = {}
    for inst in circuit.flattened():
        if inst.name == "CZ":
            qs = [chip_qubits[t.value] for t in inst.targets_copy()]
            links.update({f"{min(a, b)}-{max(a, b)}": {"cz_error": 0.006} for a, b in zip(qs[::2], qs[1::2])})
    return {"prior": {"qubits": qubits, "links": links, "measure_reset_2_ns_median": 1140.0}}


@pytest.fixture(scope="module")
def case():
    a_run = data.run("nov30_a", "black_5x3_Z_r25_29q")
    circuit, chip_qubits = data.circuit(a_run), data.chip_qubits(a_run)
    noise = decode.ChipNoise(flat_calibration(circuit, chip_qubits), chip_qubits, scale=1.0)
    noisy = decode.noisy_circuit(circuit, noise)
    events, flips = noisy.compile_detector_sampler(seed=11).sample(SHOTS, separate_observables=True)
    return circuit, chip_qubits, decode.prior_error_model(circuit, noise), events, flips[:, 0]


def test_agrees_with_matching_on_a_known_model(case):
    """Given the true model as its prior, the decoder does as well as matching with the true model."""
    circuit, _, model, events, flips = case
    plain = np.mean(pymatching.Matching.from_detector_error_model(model).decode_batch(events)[:, 0] != flips)
    matcher = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
    correlated = np.mean(matcher.decode_batch(events, enable_correlations=True)[:, 0] != flips)
    ours = decode.count_logical_errors(model, circuit.get_detector_coordinates(), events, flips, period=1) / SHOTS
    sigma = np.sqrt(plain * (1 - plain) / SHOTS)
    assert 0.02 < plain < 0.3
    assert abs(ours - correlated) < 3 * sigma  # the same matcher, without the fit
    assert ours < plain + 3 * sigma  # and no worse than plain matching


def test_random_logical_bits_give_one_half(case):
    circuit, _, model, events, _ = case
    coin = np.random.default_rng(5).integers(0, 2, SHOTS).astype(bool)
    wrong = decode.count_logical_errors(model, circuit.get_detector_coordinates(), events, coin, period=1) / SHOTS
    assert abs(wrong - 0.5) < 4 * 0.5 / np.sqrt(SHOTS)


def firing_rates(model) -> np.ndarray:
    """How often each detector fires, according to an error model."""
    rate = np.zeros(model.num_detectors)
    for inst in model.flattened():
        if inst.type == "error":
            p = inst.args_copy()[0]
            for d in {t.val for t in inst.targets_copy() if t.is_relative_detector_id()}:
                rate[d] = rate[d] * (1 - p) + (1 - rate[d]) * p
    return rate


def test_the_fit_finds_a_bad_qubit(case):
    circuit, chip_qubits, prior, _, _ = case
    # A measure qubit in the middle of the patch: the measured-and-reset qubit with the most CZ gates.
    cz_count, measured = defaultdict(int), set()
    for inst in circuit.flattened():
        qs = [t.value for t in inst.targets_copy()]
        if inst.name == "CZ":
            for q in qs:
                cz_count[q] += 1
        elif inst.name == "MR":
            measured.update(qs)
    bad = max(sorted(measured), key=lambda q: cz_count[q])
    real = decode.ChipNoise(flat_calibration(circuit, chip_qubits, bad_qubit=bad), chip_qubits, scale=1.0)
    events, _ = decode.noisy_circuit(circuit, real).compile_detector_sampler(seed=12).sample(SHOTS, separate_observables=True)

    coords = circuit.get_detector_coordinates()
    fitted = decode.fit_error_model(prior, coords, events, period=1)
    gain = firing_rates(fitted) / firing_rates(prior)
    by_place = defaultdict(list)
    for d, c in coords.items():
        by_place[tuple(c[:-1])].append(gain[d])
    found = max(by_place, key=lambda place: np.mean(by_place[place]))
    # The detectors that the bad readout really touches, from the two models and no data.
    touched = np.flatnonzero(firing_rates(decode.prior_error_model(circuit, real)) - firing_rates(prior) > 1e-3)
    assert len(touched) > 0 and found in {tuple(coords[d][:-1]) for d in touched}
