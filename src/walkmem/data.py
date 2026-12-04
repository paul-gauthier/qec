"""Read the files under data/: circuits, shots, calibration and the chip layout."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import stim

DATA = Path(__file__).resolve().parents[2] / "data"


@lru_cache(maxsize=None)
def manifest() -> dict:
    return json.loads((DATA / "manifest.json").read_text())


def runs() -> list[dict]:
    """Every memory run in the repository: one circuit, run for some thousands of shots in one job."""
    return manifest()["runs"]


def run(job: str, name: str) -> dict:
    return next(r for r in runs() if r["job"] == job and r["name"] == name)


def circuit(a_run: dict) -> stim.Circuit:
    """The circuit as it ran, without noise."""
    return stim.Circuit.from_file(str(DATA / a_run["circuit"]))


def chip_qubits(a_run: dict) -> list[int]:
    """The qubit of ibm_phoenix that each qubit of the circuit ran on."""
    return manifest()["circuit_files"][a_run["circuit"]]["chip_qubits"]


def shots(a_run: dict) -> np.ndarray:
    """The measurement record: one row per shot, one column per measurement of the circuit."""
    n = manifest()["circuit_files"][a_run["circuit"]]["measurements"]
    return stim.read_shot_data_file(path=str(DATA / a_run["shots_file"]), format="b8", num_measurements=n)


@lru_cache(maxsize=None)
def calibration(job: str) -> dict:
    return json.loads((DATA / "calibration" / f"{job}.json").read_text())


def layout() -> dict:
    return json.loads((DATA / "layout.json").read_text())


def census() -> tuple[list[int], list[tuple[dict, np.ndarray]]]:
    """The physical-qubit census: the chip qubits, and each circuit with the fraction of 1s read on each qubit."""
    cen = manifest()["census"]
    out = []
    for c in cen["circuits"]:
        bits = stim.read_shot_data_file(path=str(DATA / c["shots_file"]), format="b8", num_measurements=len(cen["qubits"]))
        out.append((c, bits.mean(axis=0)))
    return cen["qubits"], out


def job_ledger() -> list[dict]:
    """Every job of the project, also the ones this repository does not hold, with its billed QPU seconds."""
    with open(DATA / "jobs.csv") as fh:
        return list(csv.DictReader(fh))
