"""Draw the two figures of the post from the numbers that reproduce.py has just decoded.

Figure 1 is the decay of the stored value: the longest run with its fit, the best run as one point, and the decay
of the best physical qubit. Figure 2 is the chip with the patch on it, the three circuits over four rounds, and
two bars for each circuit. Nothing here measures anything. `decay_values` and `placement_values` pick the numbers
out of the result of `walkmem.post.numbers`, and the two `draw_` functions only draw them.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from . import data  # noqa: E402

INK, INK2, MUTED, GRID = "#1d1d1f", "#55555a", "#8a8a8f", "#e6e6ea"
BLUE, ORANGE, RED = "#2a78d6", "#e0662f", "#d62828"
LINK, UNUSED = "#9a9aa0", "#cfcfd4"
STYLE = {"font.family": "DejaVu Sans", "svg.fonttype": "none", "mathtext.fontset": "dejavusans", "svg.hashsalt": "walkmem"}
DPI = 220
FONT_SIZE = {"fig1_decay": 10, "fig2_placements": 9.5}

# Figure 2: one row for each circuit. "k" is a round with the data on the black squares, "w" on the white ones.
ROWS = [
    ("black", "Static, data on black", "kkkk"),
    ("white", "Static, data on white", "wwww"),
    ("walking", "Walking: swap every round", "kwkw"),
]
# The qubits that the labels of the chip map point at. Walking moves the state of qubit 36 to qubit 37 and back.
WALKING_STEP, RINGED_EXAMPLE, DEFECT_EXAMPLE = (36, 37), 63, 87
CHIP_SCALE, CHIP_ORIGIN = 0.93, (1.2, 1.7)  # one grid step of the chip and its corner, in the units of the figure
LEADER_GAP = 2.5  # points between a leader line and the thing it points at
LABEL_SIZE = 8.5


def decay_values(numbers: dict) -> dict:
    """The numbers that Figure 1 draws."""
    def value(key: str) -> float:
        return numbers[key]["value"]

    depths = value("longest_run_depths")
    return {
        "long": {
            "rounds": depths,
            "z": [value(f"fig1_Z_L_R{r}") for r in depths],
            "z_se": [numbers[f"fig1_Z_L_R{r}"]["se"] for r in depths],
            "A": value("longest_run_fit_A"),
            "eps": value("longest_run_eps_pct") / 100.0,
            "T_L_us": value("longest_run_T_L_us"),
        },
        "best": {
            "rounds": value("best_run_rounds"),
            "time_us": value("best_run_time_us"),
            "z": value("best_run_Z_L"),
            "z_se": numbers["best_run_Z_L"]["se"],
            "T_L_us": value("best_run_T_L_us"),
        },
        "physical_T2_us": value("best_T2_cpmg_us"),
        "round_time_us": value("round_time_us"),
    }


def placement_values(numbers: dict) -> dict:
    """The numbers that Figure 2 draws: for each circuit, its error per round and its lag-10 autocovariance."""
    names = {"black": "black", "white": "white", "walking": "walk"}
    return {row: {"eps_pct": numbers[f"dec1_{n}_eps_R150_pct"]["value"], "cov_lag10": numbers[f"dec1_cov10_{n}_R150"]["value"]}
            for row, n in names.items()}


def decay_labels(v: dict) -> list[str]:
    """The three lines of the legend of Figure 1."""
    return [f"Longest run, Nov 30: $T_L$ = {v['long']['T_L_us']:.0f} μs",
            f"Best run, Dec 1: $T_L$ = {v['best']['T_L_us']:.0f} μs",
            f"Best physical qubit: $T_2$ = {v['physical_T2_us']:.0f} μs (echo)"]


def bar_labels(row: dict) -> tuple[str, str]:
    """The two labels beside the bars of one row of Figure 2."""
    cov = 1e3 * row["cov_lag10"]
    return f"{row['eps_pct']:.2f}%", f"{cov:.1f}" if cov >= 1 else f"{cov:.2f}"


def draw_decay(v: dict) -> plt.Figure:
    """Figure 1: the stored value against rounds, with time on the top axis."""
    lo, be, t_round = v["long"], v["best"], v["round_time_us"]
    if abs(be["time_us"] / be["rounds"] - t_round) > 1e-3:
        raise ValueError("the two runs do not share one round time, so they cannot share one time axis")
    with plt.rc_context(STYLE | {"font.size": FONT_SIZE["fig1_decay"]}):
        fig, ax = plt.subplots(figsize=(7.2, 4.1))
        fig.subplots_adjust(left=0.1, right=0.97, bottom=0.13, top=0.86)
        r_max = 380
        r = np.linspace(0, r_max, 400)
        r_long = np.linspace(0, max(lo["rounds"]), 300)

        ax.axhline(math.exp(-1.0), color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
        ax.text(r_max - 2, math.exp(-1.0) + 0.012, "1/e", ha="right", va="bottom", color=INK2)

        # The best physical qubit: a model decay in time, drawn at the round time of the memory.
        ax.plot(r, np.exp(-r * t_round / v["physical_T2_us"]), color=MUTED, lw=1.8, ls=(0, (5, 3)), zorder=2, gid="physical")
        # The longest run: the fit only as far as its last measured round, and the five points.
        ax.plot(r_long, lo["A"] * (1.0 - 2.0 * lo["eps"]) ** r_long, color=BLUE, lw=1.8, zorder=3, gid="fit")
        ax.errorbar(lo["rounds"], lo["z"], yerr=lo["z_se"], fmt="o", ms=6.5, mfc=BLUE, mec="white", mew=1.2,
                    ecolor=BLUE, elinewidth=1.0, capsize=0, zorder=4)
        # The best run: its one measured point, with no curve.
        ax.errorbar([be["rounds"]], [be["z"]], yerr=[be["z_se"]], fmt="D", ms=6.5, mfc=ORANGE, mec="white", mew=1.2,
                    ecolor=ORANGE, elinewidth=1.0, capsize=0, zorder=5)

        handles = [Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=6.5, mfc=BLUE, mec="white", mew=1.2),
                   Line2D([], [], ls="none", marker="D", ms=6.5, mfc=ORANGE, mec="white", mew=1.2),
                   Line2D([], [], color=MUTED, lw=1.8, ls=(0, (5, 3)))]
        legend = ax.legend(handles, decay_labels(v), loc="upper right", frameon=False, handlelength=2.6, borderaxespad=0.2,
                           labelspacing=0.6)
        for text in legend.get_texts():
            text.set_color(INK)

        ax.set_xlim(0, r_max)
        ax.set_ylim(0, 1.03)
        ax.set_xticks(range(0, r_max + 1, 50))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Rounds of error correction")
        top = ax.secondary_xaxis("top", functions=(lambda x: x * t_round, lambda t: t / t_round))
        top.set_xticks(range(0, 700, 100))
        top.set_xlabel("Time (μs)", labelpad=6)
        top.spines["top"].set_color(MUTED)
        top.tick_params(colors=INK2)
        ax.set_ylabel(r"Stored value $\langle Z_L \rangle$")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=INK2)
    return fig


def _label_width(text: str) -> float:
    """Width of a chip-map label, in points."""
    return TextPath((0, 0), text, prop=FontProperties(family="DejaVu Sans", size=LABEL_SIZE)).get_extents().width


def _under_letter(text: str, upto: str, pad: float = 0.15) -> float:
    """How far across a padded label the last letter of `upto` sits, as a fraction. A leader line starts there."""
    prop = FontProperties(family="DejaVu Sans", size=LABEL_SIZE)
    full = TextPath((0, 0), text, prop=prop).get_extents()
    head = TextPath((0, 0), upto, prop=prop).get_extents()
    last = TextPath((0, 0), upto[-1], prop=prop).get_extents()
    return (pad * LABEL_SIZE + head.x1 - last.width / 2 - full.x0) / (full.width + 2 * pad * LABEL_SIZE)


def draw_placements(v: dict, layout: dict) -> plt.Figure:
    """Figure 2: the chip map on the left, then one row for each circuit with its two bars."""
    rows, columns = layout["rows"], layout["columns"]
    patch, ringed = set(layout["patch_qubits"]), layout["data_on_black"]
    poor, defects = tuple(layout["poor_link"]), set(layout["defective_qubits"])

    def xy(q: int) -> tuple[int, int]:
        """Column of qubit q, and its row counted from the bottom."""
        return q % columns, rows - 1 - q // columns

    def black(q: int) -> bool:
        return (q // columns + q % columns) % 2 == 1

    if not (set(WALKING_STEP) <= patch and WALKING_STEP[0] in ringed and not black(WALKING_STEP[1])):
        raise ValueError("the walking-step arrow no longer sits on a data qubit and its white neighbor")

    with plt.rc_context(STYLE | {"font.size": FONT_SIZE["fig2_placements"]}):
        xlim, ylim = (0.05, 31.6), (0.6, 13.5)
        width = 8.4
        fig = plt.figure(figsize=(width, width * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

        # The chip, in grid steps. Its bottom row is level with the walking row and its top row is under its title.
        chip = Affine2D().scale(CHIP_SCALE).translate(*CHIP_ORIGIN) + ax.transData
        on_chip = {"xycoords": chip, "textcoords": chip, "fontsize": LABEL_SIZE, "va": "center"}
        step_pt = 72 * width / (xlim[1] - xlim[0]) * CHIP_SCALE  # one grid step, in points

        def leader(color: str, gap: float, start: tuple[float, float]) -> dict:
            return {"arrowstyle": "-", "color": color, "lw": 0.7, "shrinkA": 0, "shrinkB": gap + LEADER_GAP, "relpos": start}

        # The links between the qubits of the patch, with the poor link in red.
        for u, w in layout["patch_links"]:
            if (u, w) != poor:
                ax.plot(*zip(xy(u), xy(w)), color=LINK, lw=1.1, zorder=1, solid_capstyle="butt", transform=chip)
        (x1, y1), (x2, _) = xy(poor[0]), xy(poor[1])
        ax.plot([x1, x2], [y1, y1], color=RED, lw=2.6, zorder=2, solid_capstyle="butt", transform=chip, gid="poor link")
        # Its label sits under the corner, a little left of the link to clear the ring beside it.
        mid, shift = (x1 + x2) / 2, 0.15
        ax.annotate("poor link", (mid, y1), xytext=(mid - shift, -0.55), **on_chip, color=RED, ha="center",
                    arrowprops=leader(RED, 1.3, (0.5 + shift * step_pt / _label_width("poor link"), 1.0)))
        # The label of the defective qubits sits in the empty lower-right corner. Its leader passes between the dots.
        right, lead_x = 9.3, 7.66
        ax.annotate("defective qubits", xy(DEFECT_EXAMPLE), xytext=(right, 0.5), **on_chip, color=RED, ha="right",
                    arrowprops=leader(RED, 3.0, (1.0 - (right - lead_x) * step_pt / _label_width("defective qubits"), 1.0)))
        # A ring around each qubit that holds the state when the data sit on black.
        for q in ringed:
            ax.plot(*[[c] for c in xy(q)], "o", ms=12.0, mfc="none", mec=BLUE, mew=1.3, zorder=3, transform=chip, gid="ring")
        # One walking step: the state of a ringed qubit moves one column to the right, and back in the next round.
        (ax0, ay0), (ax1, _) = xy(WALKING_STEP[0]), xy(WALKING_STEP[1])
        arrow_y = ay0 + 0.62
        ax.annotate("", (ax1, arrow_y), (ax0, arrow_y), xycoords=chip, textcoords=chip, zorder=4,
                    arrowprops={"arrowstyle": "<->", "color": BLUE, "lw": 1.1, "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0})
        box = {"boxstyle": "square,pad=0.15", "fc": "none", "ec": "none"}
        ax.annotate("walking steps", ((ax0 + ax1) / 2, arrow_y), xytext=(6.32, ay0 + 1.5), **on_chip, color=BLUE, ha="right",
                    bbox=box, arrowprops=leader(BLUE, 0.6, (_under_letter("walking steps", "walking steps"), 0.0)))
        ax.annotate("data on black", xy(RINGED_EXAMPLE), xytext=(1.8, 7.45), **on_chip, color=BLUE, ha="center",
                    bbox=box, arrowprops=leader(BLUE, 6.65, (_under_letter("data on black", "data o"), 0.0)))
        for q in range(layout["qubits"]):
            point = [[c] for c in xy(q)]
            if q in defects:
                ax.plot(*point, "o", ms=6.0, mfc=RED, mec="none", zorder=3, transform=chip, gid="defect")
            elif q in patch:
                ax.plot(*point, "o", ms=7.2, mfc=INK if black(q) else "white", mec=INK, mew=1.0, zorder=3, transform=chip)
            else:
                ax.plot(*point, "o", ms=3.0, mfc=UNUSED, mec="none", zorder=2, transform=chip)
        head_y = 11.9
        ax.text(CHIP_ORIGIN[0] + CHIP_SCALE * 4.5, head_y + 0.55, f"{layout['chip']}, {layout['qubits']} qubits",
                ha="center", va="bottom", color=INK2)

        # The rows: four rounds of each circuit, then its two bars.
        x0, box_w, gap, box_h = 11.8, 1.45, 0.24, 1.0
        xs = [x0 + i * (box_w + gap) for i in range(4)]
        col1, col2, col_w = 20.0, 26.2, 3.4
        row_y = [8.4, 5.0, 1.6]
        note = {"ha": "left", "va": "bottom", "color": MUTED, "fontsize": LABEL_SIZE}
        ax.text(x0, head_y + 0.55, "Round", ha="left", va="bottom", color=INK2)
        for i, x in enumerate(xs):
            ax.text(x + box_w / 2, head_y - 0.15, str(i + 1), ha="center", va="bottom", color=INK2)
        ax.text(col1, head_y + 0.55, "Logical error", ha="left", va="bottom", color=INK)
        ax.text(col1, head_y - 0.15, r"per round, $\varepsilon_L$", ha="left", va="bottom", color=INK)
        ax.text(col1, head_y - 0.95, "less is better", **note)
        ax.text(col2, head_y + 0.55, "Lingering errors", ha="left", va="bottom", color=INK)
        ax.text(col2, head_y - 0.15, "lag 10, × 10⁻³", ha="left", va="bottom", color=INK)
        ax.text(col2, head_y - 0.95, "less is better", **note)

        eps_full, cov_full, bar_h = 0.40, 5.0e-3, 0.6  # the values that would fill a column
        for (name, label, rounds_shown), yc in zip(ROWS, row_y):
            ax.text(x0, yc + box_h / 2 + 0.3, label, ha="left", va="bottom", color=INK)
            for kind, x in zip(rounds_shown, xs):
                ax.add_patch(FancyBboxPatch((x, yc - box_h / 2), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.2",
                                            fc=INK if kind == "k" else "white", ec=INK, lw=1.0, zorder=3))
            if name == "black":
                ax.text(x0, yc - box_h / 2 - 0.3, "uses the poor link every round", ha="left", va="top", color=RED,
                        fontsize=LABEL_SIZE)
            texts = bar_labels(v[name])
            for col, fraction, text in ((col1, v[name]["eps_pct"] / eps_full, texts[0]), (col2, v[name]["cov_lag10"] / cov_full, texts[1])):
                ax.add_patch(Rectangle((col, yc - bar_h / 2), col_w * fraction, bar_h, fc=BLUE, ec="none", zorder=3, gid=f"bar {name}"))
                ax.text(col + col_w * fraction + 0.2, yc, text, ha="left", va="center", color=INK)
        for col in (col1, col2):
            ax.plot([col, col], [row_y[-1] - 0.8, row_y[0] + 0.8], color=MUTED, lw=0.8, zorder=2)
    return fig


def save(numbers: dict, out_dir: Path) -> list[Path]:
    """Draw both figures from the decoded numbers and write each as PNG and SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {"fig1_decay": draw_decay(decay_values(numbers)),
               "fig2_placements": draw_placements(placement_values(numbers), data.layout())}
    written = []
    for name, fig in figures.items():
        for ext, meta in (("png", {"Software": None}), ("svg", {"Date": None, "Creator": None})):
            path = out_dir / f"{name}.{ext}"
            with plt.rc_context(STYLE | {"font.size": FONT_SIZE[name]}):
                fig.savefig(path, dpi=DPI, facecolor="white", metadata=meta)
            written.append(path)
        plt.close(fig)
    return written
