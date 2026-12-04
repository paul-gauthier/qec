"""The figures draw the numbers that reproduce.py checks against expected.json, and no others."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from walkmem import data, figures

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def numbers() -> dict:
    """The checked numbers, in the shape that walkmem.post.numbers returns them."""
    out: dict = {}
    for e in json.loads((HERE / "expected.json").read_text())["entries"]:
        out.setdefault(e["key"], {"value": e["value"], "se": e["se"]})
    return out


def words(fig: plt.Figure) -> list[str]:
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def test_decay_figure_draws_the_checked_numbers(numbers):
    v = figures.decay_values(numbers)
    fig = figures.draw_decay(v)
    ax = fig.axes[0]
    legend = " | ".join(t.get_text() for t in ax.get_legend().get_texts())
    for key in ("longest_run_T_L_us", "best_run_T_L_us", "best_T2_cpmg_us"):
        assert f"= {numbers[key]['value']:.0f} μs" in legend

    points = {line.get_marker(): line for line in ax.lines if line.get_marker() in ("o", "D")}
    depths = numbers["longest_run_depths"]["value"]
    assert list(points["o"].get_xdata()) == depths
    assert list(points["o"].get_ydata()) == [numbers[f"fig1_Z_L_R{r}"]["value"] for r in depths]
    assert list(points["D"].get_xdata()) == [numbers["best_run_rounds"]["value"]]
    assert list(points["D"].get_ydata()) == [numbers["best_run_Z_L"]["value"]]

    curves = {line.get_gid(): line for line in ax.lines if line.get_gid()}
    x, y = curves["fit"].get_data()
    assert x.max() == max(depths), "the fit is drawn only as far as the last measured round"
    eps = numbers["longest_run_eps_pct"]["value"] / 100
    assert np.allclose(y, numbers["longest_run_fit_A"]["value"] * (1 - 2 * eps) ** x)
    x, y = curves["physical"].get_data()
    assert np.allclose(y, np.exp(-x * numbers["round_time_us"]["value"] / numbers["best_T2_cpmg_us"]["value"]))
    plt.close(fig)


def test_placement_figure_draws_the_checked_numbers(numbers):
    v = figures.placement_values(numbers)
    layout = data.layout()
    fig = figures.draw_placements(v, layout)
    text = words(fig)
    keys = {"black": ("dec1_black_eps_R150_pct", "dec1_cov10_black_R150"), "white": ("dec1_white_eps_R150_pct", "dec1_cov10_white_R150"),
            "walking": ("dec1_walk_eps_R150_pct", "dec1_cov10_walk_R150")}
    bars = {name: [p for p in fig.findobj(Rectangle) if p.get_gid() == f"bar {name}"] for name in keys}
    for name, (eps_key, cov_key) in keys.items():
        eps, cov = numbers[eps_key]["value"], numbers[cov_key]["value"]
        assert v[name] == {"eps_pct": eps, "cov_lag10": cov}
        assert f"{eps:.2f}%" in text
        assert (f"{1e3 * cov:.1f}" if 1e3 * cov >= 1 else f"{1e3 * cov:.2f}") in text
        assert len(bars[name]) == 2
    # A bar's length is in proportion to its value, within each column.
    for column, key in ((0, "eps_pct"), (1, "cov_lag10")):
        ratio = bars["black"][column].get_width() / bars["white"][column].get_width()
        assert math.isclose(ratio, v["black"][key] / v["white"][key])

    # The chip map comes from data/layout.json.
    marks = [line.get_gid() for line in fig.axes[0].lines]
    assert marks.count("ring") == len(layout["data_on_black"]) == 21
    assert marks.count("defect") == len(layout["defective_qubits"]) == len(numbers["defective_qubits"]["value"])
    assert marks.count("poor link") == 1
    assert f"{layout['chip']}, {numbers['chip_qubits']['value']} qubits" in text
    assert [t for t in text if t in "1234"] == ["1", "2", "3", "4"]
    plt.close(fig)


def test_saved_files_do_not_change_between_runs(numbers, tmp_path):
    first = [p.read_bytes() for p in figures.save(numbers, tmp_path / "a")]
    second = [p.read_bytes() for p in figures.save(numbers, tmp_path / "b")]
    assert first == second
