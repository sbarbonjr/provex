"""Matplotlib swimlane figure for static, publication-quality ProVEx output.

Layout
------
  Top band    — activity nodes (circles)
                  x  = activity frequency
                  size ∝ frequency   (larger circle = more frequent)

  Bottom band — constraint nodes (squares)
                  x  = mean frequency of connected activities
                  size ∝ rule score  (larger square = higher score)
                  colour = variant
                  one row per variant, top-to-bottom by variant id

Because node size carries the score signal, the y-axis is replaced by a
clean two-band structure.  The x-axis shows actual activity frequency with
meaningful tick marks.

Start activities get a bold outer ring; end activities get a double outer
ring, matching the ProVEx formal definition.
"""

from __future__ import annotations

import math
import textwrap
import warnings
from collections import defaultdict
from typing import Collection, Dict, List, Mapping, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.figure import Figure

from provex.visualization.plotly_graph import aggregate_activity_frequency


# --------------------------------------------------------------------------- #
# Visual constants                                                             #
# --------------------------------------------------------------------------- #

_ACTIVITY_Y = 0.78          # normalised y for all activity nodes
_BAND_TOP = 0.56            # top of constraint band  (normalised)
_BAND_BOTTOM = 0.06         # bottom of constraint band (normalised)

_ACT_RADIUS_MIN = 14.0      # pts  — radius of least-frequent activity
_ACT_RADIUS_MAX = 30.0      # pts  — radius of most-frequent activity

_CON_RADIUS_MIN = 13.0      # pts  — half-side of lowest-score constraint
_CON_RADIUS_MAX = 25.0      # pts  — half-side of highest-score constraint

# Activity nodes: neutral slate so they read as "infrastructure", not data
_ACTIVITY_COLOUR = "#E2E8F0"        # cool light gray fill
_ACTIVITY_EDGE_COLOUR = "#2D3748"   # dark charcoal border
_EDGE_COLOUR = "#CBD5E0"            # muted blue-gray connector lines
_EDGE_WIDTH = 0.85

# Background / structural chrome
_BG_COLOUR = "#F8FAFC"
_BAND_SEP_COLOUR = "#CBD5E0"
_GRID_COLOUR = "#EDF2F7"
_SPINE_COLOUR = "#CBD5E0"
_BAND_LOW = "#F8FAFC"
_BAND_HIGH = "#C7DEF7"

# Constraint squares — Tableau-10 palette (well-balanced for categorical data)
_PALETTE = [
    "#4E79A7",  # steel blue
    "#F28E2B",  # warm orange
    "#59A14F",  # forest green
    "#E15759",  # coral red
    "#76B7B2",  # teal
    "#EDC948",  # golden yellow
    "#B07AA1",  # muted purple
    "#FF9DA7",  # soft pink
    "#9C755F",  # warm brown
    "#BAB0AC",  # warm gray
]

# Font stack — prefers Inter/Helvetica for a clean sans-serif look
_FONT_FAMILY = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

# rc overrides applied inside plot_provex_swimlane via rc_context
_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": _FONT_FAMILY,
    "axes.labelcolor": "#2D3748",
    "xtick.color": "#4A5568",
    "ytick.color": "#4A5568",
    "text.color": "#1A202C",
}

_TEMPLATE_ABBREV: dict[str, str] = {
    "ChainResponse": "C.Resp",
    "ChainPrecedence": "C.Prec",
    "ChainSuccession": "C.Succ",
    "Response": "Resp",
    "Precedence": "Prec",
    "Succession": "Succ",
    "AlternateResponse": "A.Resp",
    "AlternatePrecedence": "A.Prec",
    "AlternateSuccession": "A.Succ",
    "Existence": "Exist",
    "Absence": "Abs",
    "Responded Existence": "R.Ex",
    "Co-Existence": "Co-Ex",
    "Not Co-Existence": "NCo-Ex",
    "INT": "INT",
    "END": "END",
    "TIME": "TIME",
}


# --------------------------------------------------------------------------- #
# Internal helpers                                                             #
# --------------------------------------------------------------------------- #

def _abbrev(template: str) -> str:
    return _TEMPLATE_ABBREV.get(template, template[:7])


def _radius_to_scatter_size(radius_pts: float) -> float:
    """Convert a visual radius in points to a matplotlib scatter *s* value."""
    return math.pi * radius_pts ** 2


def _clip_edge_to_markers(
    ax,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    start_radius_pts: float,
    end_half_side_pts: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Trim a segment so it touches the activity circle and constraint square.

    The clipping is done in display space because marker sizes are specified in
    points rather than data coordinates.
    """
    start_disp = np.array(ax.transData.transform(start_xy), dtype=float)
    end_disp = np.array(ax.transData.transform(end_xy), dtype=float)
    vector = end_disp - start_disp
    length = float(np.hypot(vector[0], vector[1]))
    if length < 1e-9:
        return start_xy, end_xy

    direction = vector / length
    pts_to_px = ax.figure.dpi / 72.0

    start_offset = start_radius_pts * pts_to_px

    dx = abs(direction[0])
    dy = abs(direction[1])
    end_half_side_px = end_half_side_pts * pts_to_px
    candidates = []
    if dx > 1e-9:
        candidates.append(end_half_side_px / dx)
    if dy > 1e-9:
        candidates.append(end_half_side_px / dy)
    end_offset = min(candidates) if candidates else end_half_side_px

    if start_offset + end_offset >= length:
        midpoint = (start_disp + end_disp) / 2.0
        clipped_start_disp = midpoint
        clipped_end_disp = midpoint
    else:
        clipped_start_disp = start_disp + direction * start_offset
        clipped_end_disp = end_disp - direction * end_offset

    clipped_start = tuple(ax.transData.inverted().transform(clipped_start_disp))
    clipped_end = tuple(ax.transData.inverted().transform(clipped_end_disp))
    return clipped_start, clipped_end


def _scale(value: float, v_min: float, v_max: float, out_min: float, out_max: float) -> float:
    if abs(v_max - v_min) < 1e-9:
        return (out_min + out_max) / 2.0
    return out_min + (value - v_min) / (v_max - v_min) * (out_max - out_min)


def _is_dark(hex_colour: str) -> bool:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45


def _hex_to_rgb01(hex_colour: str) -> tuple[float, float, float]:
    hex_colour = hex_colour.lstrip("#")
    return tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _draw_frequency_tick_bands(
    ax,
    tick_positions: list[float],
    tick_values: list[float],
    x_min: float,
    x_max: float,
) -> None:
    """Draw x-axis background bands keyed to the actual x-tick values."""

    if not tick_positions or not tick_values or len(tick_positions) != len(tick_values):
        return

    low = np.array(_hex_to_rgb01(_BAND_LOW))
    high = np.array(_hex_to_rgb01(_BAND_HIGH))

    tick_min = min(tick_values)
    tick_max = max(tick_values)
    if abs(tick_max - tick_min) < 1e-9:
        strengths = np.full(len(tick_values), 0.5)
    else:
        strengths = np.array(
            [(value - tick_min) / (tick_max - tick_min) for value in tick_values],
            dtype=float,
        )

    boundaries = [x_min]
    for left, right in zip(tick_positions[:-1], tick_positions[1:]):
        boundaries.append((left + right) / 2.0)
    boundaries.append(x_max)

    for index, strength in enumerate(strengths):
        band_left = boundaries[index]
        band_right = boundaries[index + 1]
        band_colour = low * (1.0 - strength) + high * strength
        ax.axvspan(
            band_left,
            band_right,
            ymin=0.0,
            ymax=1.0,
            facecolor=band_colour,
            edgecolor="none",
            alpha=0.82,
            zorder=-12,
        )


# --------------------------------------------------------------------------- #
# Layout computation                                                           #
# --------------------------------------------------------------------------- #

def _compute_layout(
    graph: nx.DiGraph,
    global_freq: Dict[str, float],
) -> Tuple[dict, dict]:
    """Return (activity_data, constraint_data) with positions and sizes."""

    activities: list[dict] = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") == "activity":
            freq = float(global_freq.get(node, 1.0))
            activities.append({"name": node, "freq": freq})

    if not activities:
        return {}, {}

    # Sort left-to-right by frequency so the axis is monotone
    activities.sort(key=lambda a: a["freq"])

    freqs = [a["freq"] for a in activities]
    freq_min, freq_max = min(freqs), max(freqs)

    # x-position = rank (1-based, evenly spaced) so nodes never overlap
    # Frequency is preserved as a label on the x-axis tick
    n_act = len(activities)
    for rank, a in enumerate(activities, start=1):
        a["x"] = rank / (n_act + 1)        # normalised to (0, 1) open interval
        a["y"] = _ACTIVITY_Y
        a["radius_pts"] = _scale(a["freq"], freq_min, freq_max, _ACT_RADIUS_MIN, _ACT_RADIUS_MAX)
        a["scatter_s"] = _radius_to_scatter_size(a["radius_pts"])

    act_x = {a["name"]: a["x"] for a in activities}

    # ---- constraints ----
    constraints: list[dict] = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "constraint":
            continue
        community = int(attrs.get("community", 0) or 0)
        score = float(attrs.get("weight", 0.0))
        template = str(attrs.get("label", "Rule"))

        connected = [
            n for n in list(graph.neighbors(node)) + list(graph.predecessors(node))
            if n in act_x
        ]
        cx = float(np.mean([act_x[n] for n in connected])) if connected else freq_min
        constraints.append({
            "name": node,
            "template": template,
            "score": score,
            "community": community,
            "colour": _PALETTE[community % len(_PALETTE)],
            "x": cx,
            "anchor_x": cx,
            "connected": connected,
        })

    # y-position: one row per variant inside the constraint band
    variants = sorted({c["community"] for c in constraints})
    n_v = len(variants)
    variant_y: dict[int, float] = {}
    if n_v == 1:
        variant_y[variants[0]] = (_BAND_TOP + _BAND_BOTTOM) / 2.0
    else:
        step = (_BAND_TOP - _BAND_BOTTOM) / (n_v - 1)
        for i, v in enumerate(variants):
            variant_y[v] = _BAND_TOP - i * step

    # size: score mapped to display radius
    scores = [c["score"] for c in constraints]
    s_min, s_max = min(scores), max(scores)
    for c in constraints:
        c["lane_y"] = variant_y[c["community"]]
        c["y"] = c["lane_y"]
        c["radius_pts"] = _scale(c["score"], s_min, s_max, _CON_RADIUS_MIN, _CON_RADIUS_MAX)
        c["scatter_s"] = _radius_to_scatter_size(c["radius_pts"])

    # Spread overlapping constraints from the same variant side-by-side when
    # they share the same frequency anchor. This keeps the x semantics intact
    # while making identical placements legible.
    dodge_groups: dict[tuple[int, float], list[dict]] = defaultdict(list)
    for constraint in constraints:
        dodge_groups[(constraint["community"], round(constraint["anchor_x"], 6))].append(constraint)

    activity_step = 1.0 / (n_act + 1)
    dodge_step = min(0.042, activity_step * 0.5)
    max_drift = min(0.12, activity_step * 1.1)
    for grouped_constraints in dodge_groups.values():
        if len(grouped_constraints) <= 1:
            continue
        grouped_constraints.sort(key=lambda item: (item["template"], item["name"]))
        midpoint = (len(grouped_constraints) - 1) / 2.0
        for index, constraint in enumerate(grouped_constraints):
            offset = (index - midpoint) * dodge_step
            offset = max(-max_drift, min(max_drift, offset))
            constraint["x"] = constraint["anchor_x"] + offset

    # When constraints remain tightly packed after the horizontal dodge,
    # apply a small vertical micro-offset inside the variant lane.
    lane_height = (_BAND_TOP - _BAND_BOTTOM) / max(1, n_v - 1) if n_v > 1 else (_BAND_TOP - _BAND_BOTTOM)
    vertical_step = min(0.055, lane_height * 0.35)
    max_vertical_drift = min(0.09, lane_height * 0.42)
    crowd_groups: list[list[dict]] = []
    for community in variants:
        lane_constraints = sorted(
            (item for item in constraints if item["community"] == community),
            key=lambda item: item["x"],
        )
        current_group: list[dict] = []
        for constraint in lane_constraints:
            if current_group and constraint["x"] - current_group[-1]["x"] > dodge_step * 1.8:
                crowd_groups.append(current_group)
                current_group = []
            current_group.append(constraint)
        if current_group:
            crowd_groups.append(current_group)

    for grouped_constraints in crowd_groups:
        if len(grouped_constraints) <= 1:
            continue
        grouped_constraints.sort(key=lambda item: (item["score"], item["template"], item["name"]))
        base_y = grouped_constraints[0]["lane_y"]
        for index, constraint in enumerate(grouped_constraints):
            if math.isclose(base_y, _BAND_BOTTOM):
                offset = index * vertical_step
            elif math.isclose(base_y, _BAND_TOP):
                offset = -index * vertical_step
            else:
                midpoint = (len(grouped_constraints) - 1) / 2.0
                offset = (index - midpoint) * vertical_step
            offset = max(-max_vertical_drift, min(max_vertical_drift, offset))
            constraint["y"] = base_y + offset

    act_lookup = {a["name"]: a for a in activities}
    con_lookup = {c["name"]: c for c in constraints}
    return act_lookup, con_lookup


# --------------------------------------------------------------------------- #
# Drawing helpers                                                              #
# --------------------------------------------------------------------------- #

def _draw_edges(ax, act_lookup: dict, con_lookup: dict, graph: nx.DiGraph) -> None:
    for con_name, c in con_lookup.items():
        for act_name in c["connected"]:
            if act_name not in act_lookup:
                continue
            a = act_lookup[act_name]
            (start_x, start_y), (end_x, end_y) = _clip_edge_to_markers(
                ax,
                (a["x"], a["y"]),
                (c["x"], c["y"]),
                start_radius_pts=a["radius_pts"],
                end_half_side_pts=c["radius_pts"],
            )
            ax.plot(
                [start_x, end_x],
                [start_y, end_y],
                color=_EDGE_COLOUR,
                linewidth=_EDGE_WIDTH,
                zorder=1,
                solid_capstyle="round",
            )


def _draw_constraints(ax, con_lookup: dict) -> None:
    for c in con_lookup.values():
        ax.scatter(
            c["x"], c["y"],
            s=c["scatter_s"],
            c=c["colour"],
            marker="s",
            edgecolors="#2D3748",
            linewidths=0.6,
            zorder=3,
            alpha=0.92,
        )
        label_colour = "white" if _is_dark(c["colour"]) else "#1A202C"
        ax.annotate(
            _abbrev(c["template"]),
            xy=(c["x"], c["y"]),
            ha="center", va="center",
            fontsize=12.5,
            fontweight="semibold",
            color=label_colour,
            zorder=4,
        )


def _draw_activities(
    ax,
    act_lookup: dict,
    start_activities: set,
    end_activities: set,
) -> None:
    for activity_index, a in enumerate(act_lookup.values()):
        x, y = a["x"], a["y"]
        s = a["scatter_s"]
        r = a["radius_pts"]

        # Start activity: bold outer ring drawn first (behind main circle)
        if a["name"] in start_activities:
            ax.scatter(
                x, y,
                s=_radius_to_scatter_size(r + 5),
                facecolors="none",
                edgecolors="black",
                linewidths=2.8,
                zorder=4,
                marker="o",
            )

        # End activity: double outer rings
        if a["name"] in end_activities:
            ax.scatter(x, y, s=_radius_to_scatter_size(r + 4),
                       facecolors="none", edgecolors="black",
                       linewidths=1.0, zorder=4, marker="o")
            ax.scatter(x, y, s=_radius_to_scatter_size(r + 7),
                       facecolors="none", edgecolors="black",
                       linewidths=1.0, zorder=4, marker="o")

        # Main circle
        ax.scatter(
            x, y,
            s=s,
            c=_ACTIVITY_COLOUR,
            edgecolors=_ACTIVITY_EDGE_COLOUR,
            linewidths=1.5,
            zorder=5,
            marker="o",
        )

        # Wrap long names and place them above the circle so they do not run
        # into the constraint lanes when the figure is reduced to page width.
        activity_label = "\n".join(
            textwrap.wrap(
                a["name"].replace("_", "_ "),
                width=13,
                break_long_words=False,
                break_on_hyphens=False,
            )
        ).replace("_ ", "_")
        ax.annotate(
            activity_label,
            xy=(x, y),
            xytext=(0, r + 5 + (activity_index % 2) * 24),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=14.5,
            color="#2D3748",
            fontweight="medium",
            zorder=6,
        )


# --------------------------------------------------------------------------- #
# Legend                                                                       #
# --------------------------------------------------------------------------- #

def _build_legend(
    ax,
    con_lookup: dict,
    start_activities: set,
    end_activities: set,
    group_labels: Mapping[int, str],
) -> None:
    variants = sorted({c["community"] for c in con_lookup.values()})
    handles: list = []

    handles.append(mpatches.Patch(
        facecolor=_ACTIVITY_COLOUR,
        edgecolor=_ACTIVITY_EDGE_COLOUR,
        linewidth=1.0,
        label="Activity  (○ size → frequency)",
    ))
    handles.append(mpatches.Patch(
        facecolor="none", edgecolor="none",
        label="□ size → rule score",
    ))

    if start_activities:
        handles.append(mpatches.Patch(
            facecolor="none", edgecolor=_ACTIVITY_EDGE_COLOUR,
            linewidth=2.5,
            label="Bold ring = start activity",
        ))
    if end_activities:
        handles.append(mpatches.Patch(
            facecolor="none", edgecolor=_ACTIVITY_EDGE_COLOUR,
            linewidth=1.0,
            label="Double ring = end activity",
        ))

    for v in variants:
        colour = _PALETTE[v % len(_PALETTE)]
        n_rules = sum(1 for c in con_lookup.values() if c["community"] == v)
        handles.append(mpatches.Patch(
            facecolor=colour,
            edgecolor="#2D3748",
            linewidth=0.6,
            label=f"{group_labels.get(v, f'Variant {v + 1}')}  ({n_rules} rules)",
        ))

    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(5, len(handles)),
        columnspacing=1.4,
        handletextpad=0.6,
        borderaxespad=0.2,
        fontsize=14,
        framealpha=0.95,
        edgecolor=_SPINE_COLOUR,
        facecolor="white",
    )


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #

def plot_provex_swimlane(
    graph: nx.DiGraph,
    activity_freq: Dict,
    start_activities: Optional[Collection[str]] = None,
    end_activities: Optional[Collection[str]] = None,
    title: str = "ProVEx",
    figsize: Optional[Tuple[float, float]] = None,
    group_labels: Optional[Mapping[int, str]] = None,
) -> Figure:
    """Return a Matplotlib figure with the ProVEx swimlane layout.

    Parameters
    ----------
    graph:
        Directed NetworkX graph produced by ``build_nx_from_graph_data``.
    activity_freq:
        Per-variant or flat activity frequency mapping.
    start_activities:
        Activity names to mark with a bold outer ring.
    end_activities:
        Activity names to mark with a double outer ring.
    title:
        Figure title (plain text, not HTML).
    figsize:
        Optional Matplotlib figure size in inches ``(width, height)``.
        When omitted, the width is adapted to the number of activities.
    group_labels:
        Optional display labels keyed by numeric group/community identifier.

    Returns
    -------
    matplotlib.figure.Figure
        The figure can be saved with ``fig.savefig(path, dpi=300)``.
        Use ``format="svg"`` or ``format="pdf"`` for publication output.
    """
    start_acts: set[str] = set(start_activities or [])
    end_acts: set[str] = set(end_activities or [])
    display_group_labels = dict(group_labels or {})

    global_freq = aggregate_activity_frequency(activity_freq)
    act_lookup, con_lookup = _compute_layout(graph, global_freq)

    with plt.rc_context(_RC):
        if figsize is None:
            activity_count = max(
                1,
                sum(
                    1
                    for _, attrs in graph.nodes(data=True)
                    if attrs.get("node_type") == "activity"
                ),
            )
            auto_width = min(24.0, max(11.0, 8.5 + activity_count * 0.75))
            figsize = (auto_width, 7.2)

        fig, ax = plt.subplots(figsize=figsize)

        if not act_lookup:
            ax.set_title(title)
            return fig

        # ---- background ----
        ax.set_facecolor(_BG_COLOUR)
        fig.patch.set_facecolor("white")

        all_x = [a["x"] for a in act_lookup.values()]
        n_act = len(act_lookup)
        step = 1.0 / (n_act + 1)
        x_pad = step * 0.6
        x_min = min(all_x) - x_pad
        x_max = max(all_x) + x_pad
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, 1)

        acts_sorted = sorted(act_lookup.values(), key=lambda a: a["x"])
        tick_positions = [a["x"] for a in acts_sorted]
        tick_values = [float(a["freq"]) for a in acts_sorted]
        _draw_frequency_tick_bands(ax, tick_positions, tick_values, x_min, x_max)

        # Horizontal band separator
        sep_y = (_ACTIVITY_Y + _BAND_TOP) / 2.0
        ax.axhline(sep_y, color=_BAND_SEP_COLOUR, linewidth=0.8, zorder=0)

        # Subtle vertical grid lines at each activity position
        for a in act_lookup.values():
            ax.axvline(a["x"], color=_GRID_COLOUR, linewidth=0.5, linestyle=":", zorder=0)

        # ---- nodes and edges ----
        _draw_edges(ax, act_lookup, con_lookup, graph)
        _draw_constraints(ax, con_lookup)
        _draw_activities(ax, act_lookup, start_acts, end_acts)

        # x-axis: rank positions, labelled with actual frequency values
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(
            [f"{a['freq']:.0f}" for a in acts_sorted],
            fontsize=14,
        )
        ax.set_xlabel(
            "Activity Frequency  (left → right = least → most frequent)",
            fontsize=14.5,
            labelpad=7,
            color="#4A5568",
        )

        # y-axis: band labels only
        variants_sorted = sorted({c["community"] for c in con_lookup.values()})
        variant_y_vals = [
            next(c["lane_y"] for c in con_lookup.values() if c["community"] == variant)
            for variant in variants_sorted
        ]
        ax.set_yticks([_ACTIVITY_Y] + variant_y_vals)
        ax.set_yticklabels(
            ["Activities"]
            + [display_group_labels.get(v, f"Variant {v + 1}") for v in variants_sorted],
            fontsize=14,
        )
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, color=_SPINE_COLOUR)

        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(_SPINE_COLOUR)
        ax.spines["bottom"].set_color(_SPINE_COLOUR)

        # ---- legend and title ----
        _build_legend(ax, con_lookup, start_acts, end_acts, display_group_labels)
        ax.set_title(
            title,
            fontsize=18,
            fontweight="semibold",
            color="#1A202C",
            pad=74,
            loc="left",
        )

        fig.tight_layout()
    return fig


def save_provex_figure(
    figure: Figure,
    path,
    dpi: int = 300,
    fmt: str = "svg",
) -> None:
    """Save a ProVEx swimlane figure to disk.

    Parameters
    ----------
    figure:
        Figure returned by ``plot_provex_swimlane``.
    path:
        Output file path. The extension is set by ``fmt`` if not already present.
    dpi:
        Resolution for raster formats (PNG, PDF).  Ignored for SVG.
    fmt:
        ``"svg"`` (default, best for papers), ``"pdf"``, or ``"png"``.
    """
    from pathlib import Path as _Path
    out = _Path(path)
    if out.suffix.lstrip(".").lower() != fmt:
        out = out.with_suffix(f".{fmt}")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=dpi, format=fmt, bbox_inches="tight")


def plot_vexg_swimlane(*args, **kwargs) -> Figure:
    """Deprecated alias of :func:`plot_provex_swimlane`.

    .. deprecated:: 1.0.0
       Use :func:`plot_provex_swimlane`. This alias will be removed in 2.0.
    """

    warnings.warn(
        "plot_vexg_swimlane is deprecated and will be removed in ProVEx 2.0; "
        "use plot_provex_swimlane instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return plot_provex_swimlane(*args, **kwargs)


def save_vexg_figure(*args, **kwargs) -> None:
    """Deprecated alias of :func:`save_provex_figure`.

    .. deprecated:: 1.0.0
       Use :func:`save_provex_figure`. This alias will be removed in 2.0.
    """

    warnings.warn(
        "save_vexg_figure is deprecated and will be removed in ProVEx 2.0; "
        "use save_provex_figure instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    save_provex_figure(*args, **kwargs)
