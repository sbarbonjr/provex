"""Plotly-based ProVEx visualization extracted from the prototype notebooks."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict

import networkx as nx
import numpy as np


PLOTLY_IMPORT_ERROR = (
    "Plotly is required for ProVEx visualization.\n"
    "Install it in the local environment with:\n"
    "  python -m pip install plotly"
)


def require_plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError(PLOTLY_IMPORT_ERROR) from exc
    return go


def _display_variant_label(community: object) -> object:
    """Map zero-based numeric community ids to one-based display labels."""

    if isinstance(community, int):
        return community + 1
    return community


def aggregate_activity_frequency(activity_freq: Dict) -> Dict[str, float]:
    """Aggregate nested variant activity frequencies into a flat mapping."""

    if not activity_freq:
        return {}

    sample = next(iter(activity_freq.values()))
    if isinstance(sample, dict):
        combined: Counter[str] = Counter()
        for freq_map in activity_freq.values():
            combined.update(freq_map)
        return dict(combined)

    return dict(activity_freq)


def _normalize(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    array = np.array(list(values.values()), dtype=float)
    min_value = float(array.min())
    max_value = float(array.max())
    if abs(max_value - min_value) < 1e-9:
        return {key: 0.5 for key in values}
    return {
        key: (float(value) - min_value) / (max_value - min_value)
        for key, value in values.items()
    }


def _normalize_pair_map(
    values: Dict[str, tuple[float, float]]
) -> Dict[str, tuple[float, float]]:
    if not values:
        return {}

    xs = np.array([pair[0] for pair in values.values()], dtype=float)
    ys = np.array([pair[1] for pair in values.values()], dtype=float)

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    x_span = x_max - x_min
    y_span = y_max - y_min

    normalized = {}
    for node, (x_value, y_value) in values.items():
        x_norm = 0.5 if abs(x_span) < 1e-9 else (x_value - x_min) / x_span
        y_norm = 0.5 if abs(y_span) < 1e-9 else (y_value - y_min) / y_span
        normalized[node] = (x_norm, y_norm)
    return normalized


def _pack_component_layout(
    graph: nx.DiGraph,
    x_values: Dict[str, float],
    y_values: Dict[str, float],
) -> Dict[str, tuple[float, float]]:
    """Pack disconnected components into a grid so they use the canvas better."""

    undirected = graph.to_undirected()
    components = sorted(nx.connected_components(undirected), key=len, reverse=True)
    if not components:
        return {}
    if len(components) == 1:
        return {node: (x_values[node], y_values[node]) for node in x_values}

    columns = max(1, math.ceil(math.sqrt(len(components))))
    rows = math.ceil(len(components) / columns)
    cell_width = 1.0 / columns
    cell_height = 1.0 / rows
    inner_padding = 0.16

    packed_positions: Dict[str, tuple[float, float]] = {}
    for index, component in enumerate(components):
        row = index // columns
        col = index % columns

        component_positions = {
            node: (x_values[node], y_values[node])
            for node in component
            if node in x_values and node in y_values
        }
        normalized_component = _normalize_pair_map(component_positions)

        left = col * cell_width
        bottom = row * cell_height
        usable_width = cell_width * (1 - inner_padding)
        usable_height = cell_height * (1 - inner_padding)
        x_offset = left + (cell_width - usable_width) / 2
        y_offset = bottom + (cell_height - usable_height) / 2

        for node, (x_norm, y_norm) in normalized_component.items():
            packed_positions[node] = (
                x_offset + x_norm * usable_width,
                y_offset + y_norm * usable_height,
            )

    return packed_positions


def compute_quantitative_layout(
    graph: nx.DiGraph,
    activity_freq: Dict,
    width: int = 1600,
    height: int = 1000,
    log_scale: bool = True,
    grid_size: float = 0.1,
    jitter: float = 0.6,
) -> Dict[str, tuple[float, float]]:
    """Compute activity/constraint positions using the notebook quantitative logic."""

    if not graph.nodes:
        return {}

    global_freq = aggregate_activity_frequency(activity_freq)

    x_values: Dict[str, float] = {}
    y_values: Dict[str, float] = {}

    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "activity":
            continue
        frequency = float(global_freq.get(node, 1))
        linked_edges = list(graph.in_edges(node, data=True)) + list(
            graph.out_edges(node, data=True)
        )
        scores = [edge_data.get("weight", 0.0) for _, _, edge_data in linked_edges]
        average_score = float(np.mean(scores)) if scores else 0.0
        x_values[node] = np.log10(frequency + 1) if log_scale else frequency
        y_values[node] = average_score

    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "constraint":
            continue
        linked_activities = [n for n in graph.neighbors(node) if n in x_values] + [
            n for n in graph.predecessors(node) if n in x_values
        ]
        if linked_activities:
            x_values[node] = float(np.mean([x_values[n] for n in linked_activities]))
            y_values[node] = float(np.mean([y_values[n] for n in linked_activities]))
        else:
            x_values[node] = 0.0
            y_values[node] = 0.0

    x_norm = _normalize(x_values)

    y_shifted = {key: max(value, 1e-9) for key, value in y_values.items()}
    y_log = {key: np.log10(value + 1) for key, value in y_shifted.items()}
    y_norm = _normalize(y_log)
    sparse_fraction = np.mean(np.array(list(y_shifted.values())) < 0.05)
    exp_factor = 0.4 if sparse_fraction > 0.5 else 0.6
    y_scaled = {key: float(np.power(value, exp_factor)) for key, value in y_norm.items()}

    cell_occupancy = defaultdict(list)
    for node in x_norm:
        gx = int(x_norm[node] / grid_size)
        gy = int(y_scaled[node] / grid_size)
        cell_occupancy[(gx, gy)].append(node)

    for nodes in cell_occupancy.values():
        if len(nodes) <= 1:
            continue
        for node in nodes:
            offset_x = (hash(node) % 1000 / 1000 - 0.5) * jitter * grid_size
            offset_y = (hash(node[::-1]) % 1000 / 1000 - 0.5) * jitter * grid_size
            x_norm[node] += offset_x
            y_scaled[node] += offset_y

    packed_positions = _pack_component_layout(graph, x_norm, y_scaled)
    normalized_positions = _normalize_pair_map(packed_positions)
    canvas_padding_x = width * 0.08
    canvas_padding_y = height * 0.08
    usable_width = width - 2 * canvas_padding_x
    usable_height = height - 2 * canvas_padding_y

    return {
        node: (
            canvas_padding_x + coords[0] * usable_width,
            canvas_padding_y + coords[1] * usable_height,
        )
        for node, coords in normalized_positions.items()
    }


def _compute_quantitative_axes_positions(
    graph: nx.DiGraph,
    activity_freq: Dict,
    log_scale: bool = True,
) -> Dict[str, tuple[float, float]]:
    """Compute literal quantitative coordinates for plotting with visible axes."""

    if not graph.nodes:
        return {}

    global_freq = aggregate_activity_frequency(activity_freq)

    x_values: Dict[str, float] = {}
    y_values: Dict[str, float] = {}

    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "activity":
            continue
        frequency = float(global_freq.get(node, 1))
        linked_edges = list(graph.in_edges(node, data=True)) + list(
            graph.out_edges(node, data=True)
        )
        scores = [edge_data.get("weight", 0.0) for _, _, edge_data in linked_edges]
        average_score = float(np.mean(scores)) if scores else 0.0
        x_values[node] = np.log10(frequency + 1) if log_scale else frequency
        y_values[node] = average_score

    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "constraint":
            continue
        linked_activities = [n for n in graph.neighbors(node) if n in x_values] + [
            n for n in graph.predecessors(node) if n in x_values
        ]
        if linked_activities:
            x_values[node] = float(np.mean([x_values[n] for n in linked_activities]))
            y_values[node] = float(np.mean([y_values[n] for n in linked_activities]))
        else:
            x_values[node] = 0.0
            y_values[node] = 0.0

    cell_occupancy = defaultdict(list)
    grid_size_x = 0.035
    grid_size_y = 0.035
    for node in x_values:
        gx = int(x_values[node] / grid_size_x) if grid_size_x else 0
        gy = int(y_values[node] / grid_size_y) if grid_size_y else 0
        cell_occupancy[(gx, gy)].append(node)

    adjusted_positions = {
        node: (float(x_values[node]), float(y_values[node])) for node in x_values
    }
    for nodes in cell_occupancy.values():
        if len(nodes) <= 1:
            continue
        for node in nodes:
            offset_x = (hash(node) % 1000 / 1000 - 0.5) * grid_size_x * 0.45
            offset_y = (hash(node[::-1]) % 1000 / 1000 - 0.5) * grid_size_y * 0.45
            base_x, base_y = adjusted_positions[node]
            adjusted_positions[node] = (base_x + offset_x, max(base_y + offset_y, 0.0))

    return adjusted_positions


def _axis_range(values: list[float], padding_fraction: float = 0.08) -> list[float] | None:
    """Return a padded axis range tightly wrapped around the plotted values."""

    if not values:
        return None

    lower = float(min(values))
    upper = float(max(values))
    span = upper - lower

    if span < 1e-9:
        padding = max(abs(lower) * padding_fraction, 0.1)
    else:
        padding = span * padding_fraction

    return [lower - padding, upper + padding]


def _base_palette() -> list[str]:
    return [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]


def _base_symbols() -> list[str]:
    return [
        "square",
        "diamond",
        "cross",
        "x",
        "triangle-up",
        "triangle-down",
        "star",
        "hexagon",
        "hourglass",
    ]


def _activity_role(
    graph: nx.DiGraph,
    node: str,
    start_activities: set[str] | None = None,
    end_activities: set[str] | None = None,
) -> str:
    """Infer a basic process role for an activity from incoming/outgoing constraints."""

    if start_activities and node in start_activities:
        return "start"
    if end_activities and node in end_activities:
        return "end"

    predecessors = list(graph.predecessors(node))
    successors = list(graph.successors(node))

    has_incoming = len(predecessors) > 0
    has_outgoing = len(successors) > 0

    if not has_incoming and has_outgoing:
        return "start"
    if has_incoming and not has_outgoing:
        return "end"
    if not has_incoming and not has_outgoing:
        return "start"
    return "activity"


def _apply_variant_offsets(
    graph: nx.DiGraph,
    positions: Dict[str, tuple[float, float]],
) -> Dict[str, tuple[float, float]]:
    """Spread constraint nodes deterministically around their anchor positions."""

    adjusted = dict(positions)
    grouped_constraints: dict[tuple[tuple[str, ...], object], list[str]] = defaultdict(list)

    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "constraint" or node not in adjusted:
            continue

        neighbors = sorted(
            [
                neighbor
                for neighbor in set(graph.predecessors(node)).union(graph.successors(node))
                if graph.nodes[neighbor].get("node_type") == "activity"
            ]
        )
        community = attrs.get("community")
        grouped_constraints[(tuple(neighbors), community)].append(node)

    for (neighbors, community), nodes in grouped_constraints.items():
        if not nodes:
            continue

        if len(neighbors) >= 2:
            x0, y0 = adjusted[neighbors[0]]
            x1, y1 = adjusted[neighbors[-1]]
            dx = x1 - x0
            dy = y1 - y0
            length = max(math.hypot(dx, dy), 1e-9)
            perp_x = -dy / length
            perp_y = dx / length
        else:
            perp_x, perp_y = 0.0, 1.0

        community_index = int(community or 0)
        base_shift = ((community_index % 7) - 3) * 14.0

        for index, node in enumerate(sorted(nodes)):
            center_x, center_y = adjusted[node]
            sibling_shift = (index - (len(nodes) - 1) / 2.0) * 14.0
            total_shift = base_shift + sibling_shift
            adjusted[node] = (
                center_x + perp_x * total_shift,
                center_y + perp_y * total_shift,
            )

    return adjusted


def _refine_positions_for_collisions(
    graph: nx.DiGraph,
    positions: Dict[str, tuple[float, float]],
    iterations: int = 20,
) -> Dict[str, tuple[float, float]]:
    """Apply bounded overlap reduction while keeping nodes near their anchors."""

    anchors = dict(positions)
    refined = dict(positions)

    radii = {}
    mobility = {}
    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") == "activity":
            radii[node] = 42.0
            mobility[node] = 0.18
        else:
            radii[node] = 24.0
            mobility[node] = 0.65

    nodes = list(refined.keys())
    for _ in range(iterations):
        deltas = {node: np.array([0.0, 0.0], dtype=float) for node in nodes}

        for i, first in enumerate(nodes):
            x1, y1 = refined[first]
            for second in nodes[i + 1 :]:
                x2, y2 = refined[second]
                dx = x2 - x1
                dy = y2 - y1
                distance = math.hypot(dx, dy)
                min_distance = radii[first] + radii[second]

                if distance >= min_distance:
                    continue

                if distance < 1e-9:
                    angle = ((hash(first) ^ hash(second)) % 360) * math.pi / 180.0
                    dx = math.cos(angle)
                    dy = math.sin(angle)
                    distance = 1.0

                overlap = min_distance - distance
                ux = dx / distance
                uy = dy / distance
                push = overlap * 0.5
                deltas[first] -= np.array([ux * push, uy * push], dtype=float)
                deltas[second] += np.array([ux * push, uy * push], dtype=float)

        for node in nodes:
            current = np.array(refined[node], dtype=float)
            anchor = np.array(anchors[node], dtype=float)
            current += deltas[node] * mobility[node]

            max_drift = 26.0 if graph.nodes[node].get("node_type") == "activity" else 72.0
            drift = current - anchor
            drift_norm = float(np.linalg.norm(drift))
            if drift_norm > max_drift:
                current = anchor + drift / drift_norm * max_drift

            refined[node] = (float(current[0]), float(current[1]))

    return refined


def _post_process_positions(
    graph: nx.DiGraph,
    positions: Dict[str, tuple[float, float]],
) -> Dict[str, tuple[float, float]]:
    """Make the layout more readable with deterministic offsets and collision reduction."""

    offset_positions = _apply_variant_offsets(graph, positions)
    return _refine_positions_for_collisions(graph, offset_positions)


def _text_position_for_point(
    x_value: float,
    y_value: float,
    center_x: float,
    center_y: float,
    prefer_vertical: bool = False,
) -> str:
    """Choose an external text position based on direction from the layout centroid."""

    dx = x_value - center_x
    dy = y_value - center_y

    if prefer_vertical or abs(dy) >= abs(dx):
        return "bottom center" if dy < 0 else "top center"
    return "middle left" if dx > 0 else "middle right"


def _build_plot_traces(
    graph: nx.DiGraph,
    positions: Dict[str, tuple[float, float]],
    activity_freq: Dict,
    include_coordinates_in_hover: bool,
    start_activities: set[str] | None = None,
    end_activities: set[str] | None = None,
):
    """Build shared Plotly traces for quantitative and compact views."""

    go = require_plotly()
    if positions:
        center_x = float(np.mean([pair[0] for pair in positions.values()]))
        center_y = float(np.mean([pair[1] for pair in positions.values()]))
    else:
        center_x = 0.0
        center_y = 0.0

    edge_traces = []
    for source, target, edge_data in graph.edges(data=True):
        if source not in positions or target not in positions:
            continue
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_traces.append(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    width=float(np.clip(edge_data.get("weight", 1) * 1.5, 1, 4)),
                    color="rgba(150,150,150,0.35)",
                ),
                hoverinfo="none",
                showlegend=False,
            )
        )

    aggregated_freq = aggregate_activity_frequency(activity_freq)
    activity_points = {
        "start": {"x": [], "y": [], "text": [], "hover": [], "size": [], "labels": [], "textposition": []},
        "end": {"x": [], "y": [], "text": [], "hover": [], "size": [], "labels": [], "textposition": []},
        "activity": {"x": [], "y": [], "text": [], "hover": [], "size": [], "labels": [], "textposition": []},
    }

    palette = _base_palette()
    symbols = _base_symbols()

    constraint_payloads = []
    for node, attrs in graph.nodes(data=True):
        if node not in positions:
            continue
        x, y = positions[node]
        if attrs.get("node_type") == "activity":
            frequency = float(aggregated_freq.get(node, 1))
            role = _activity_role(
                graph,
                node,
                start_activities=start_activities,
                end_activities=end_activities,
            )
            point = activity_points[role]
            point["x"].append(x)
            point["y"].append(y)
            point["size"].append(float(np.clip(frequency * 15, 25, 120)))
            point["labels"].append(node)
            point["textposition"].append(
                _text_position_for_point(
                    x,
                    y,
                    center_x,
                    center_y,
                    prefer_vertical=(role != "activity"),
                )
            )
            if include_coordinates_in_hover:
                point["hover"].append(
                    f"{node}<br>Freq={frequency:.1f}<br>X={x:.2f}<br>Y={y:.2f}"
                )
            else:
                point["hover"].append(f"{node}<br>Freq={frequency:.1f}")
        elif attrs.get("node_type") == "constraint":
            community = int(attrs.get("community", 0) or 0)
            hover_lines = [
                f"<b>{attrs.get('label', 'Rule')}</b>",
                f"Score={attrs.get('weight', 0):.2f}",
            ]
            if include_coordinates_in_hover:
                hover_lines.extend([f"X={x:.2f}", f"Y={y:.2f}"])
            hover_lines.append(f"Variant={_display_variant_label(community)}")
            constraint_payloads.append(
                {
                    "x": x,
                    "y": y,
                    "size": float(np.clip(attrs.get("weight", 1) * 10, 10, 60)),
                    "text": "<br>".join(hover_lines),
                    "label": attrs.get("label", "Rule"),
                    "community": community,
                    "color": palette[community % len(palette)],
                    "symbol": symbols[(community // len(palette)) % len(symbols)],
                    "textposition": _text_position_for_point(x, y, center_x, center_y),
                }
            )

    activity_traces = []

    if activity_points["start"]["x"]:
        activity_traces.append(
            go.Scatter(
                x=activity_points["start"]["x"],
                y=activity_points["start"]["y"],
                mode="markers+text",
                text=activity_points["start"]["labels"],
                textposition=activity_points["start"]["textposition"],
                marker=dict(
                    size=activity_points["start"]["size"],
                    color="skyblue",
                    line=dict(width=10, color="black"),
                    symbol="circle",
                ),
                hovertext=activity_points["start"]["hover"],
                hoverinfo="text",
                name="Start Activity",
                legendrank=10,
            )
        )

    if activity_points["end"]["x"]:
        activity_traces.append(
            go.Scatter(
                x=activity_points["end"]["x"],
                y=activity_points["end"]["y"],
                mode="markers+text",
                text=activity_points["end"]["labels"],
                textposition=activity_points["end"]["textposition"],
                marker=dict(
                    size=activity_points["end"]["size"],
                    color="white",
                    line=dict(width=6, color="black"),
                    symbol="circle",
                ),
                hovertext=activity_points["end"]["hover"],
                hoverinfo="text",
                name="End Activity",
                legendrank=20,
            )
        )
        activity_traces.append(
            go.Scatter(
                x=activity_points["end"]["x"],
                y=activity_points["end"]["y"],
                mode="markers",
                marker=dict(
                    size=[max(size * 0.22, 8) for size in activity_points["end"]["size"]],
                    color="black",
                    symbol="diamond",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if activity_points["activity"]["x"]:
        activity_traces.append(
            go.Scatter(
                x=activity_points["activity"]["x"],
                y=activity_points["activity"]["y"],
                mode="markers+text",
                text=activity_points["activity"]["labels"],
                textposition=activity_points["activity"]["textposition"],
                marker=dict(
                    size=activity_points["activity"]["size"],
                    color="skyblue",
                    line=dict(width=2, color="black"),
                    symbol="circle",
                ),
                hovertext=activity_points["activity"]["hover"],
                hoverinfo="text",
                name="Activities",
                legendrank=30,
            )
        )

    constraint_traces = []
    for community in sorted({payload["community"] for payload in constraint_payloads}):
        entries = [payload for payload in constraint_payloads if payload["community"] == community]
        rule_count = len(entries)
        constraint_traces.append(
            go.Scatter(
                x=[entry["x"] for entry in entries],
                y=[entry["y"] for entry in entries],
                mode="markers+text",
                text=[entry["label"] for entry in entries],
                textposition=[entry["textposition"] for entry in entries],
                marker=dict(
                    size=[entry["size"] for entry in entries],
                    color=[entry["color"] for entry in entries],
                    symbol=[entry["symbol"] for entry in entries],
                    line=dict(width=1.5, color="black"),
                ),
                hovertext=[entry["text"] for entry in entries],
                hoverinfo="text",
                name=f"Variant {_display_variant_label(community)} -- {rule_count} rules",
                legendrank=100 + int(community),
            )
        )

    activity_x = []
    activity_y = []
    for role in ("start", "end", "activity"):
        activity_x.extend(activity_points[role]["x"])
        activity_y.extend(activity_points[role]["y"])

    return edge_traces, activity_traces, constraint_traces, constraint_payloads, activity_x, activity_y


def plot_quantitative_provex(
    graph: nx.DiGraph,
    activity_freq: Dict,
    width: int = 1100,
    height: int = 700,
    title: str = "ProVEx Quantitative View",
    start_activities: list[str] | set[str] | None = None,
    end_activities: list[str] | set[str] | None = None,
):
    """Create the notebook-style quantitative ProVEx plot as a Plotly figure."""

    go = require_plotly()

    if not graph.nodes:
        return go.Figure()

    positions = _compute_quantitative_axes_positions(
        graph,
        activity_freq=activity_freq,
    )
    positions = _post_process_positions(graph, positions)
    (
        edge_traces,
        activity_traces,
        constraint_traces,
        constraint_payloads,
        activity_x,
        activity_y,
    ) = _build_plot_traces(
        graph,
        positions,
        activity_freq=activity_freq,
        include_coordinates_in_hover=True,
        start_activities=set(start_activities or []),
        end_activities=set(end_activities or []),
    )

    plotted_x = activity_x + [entry["x"] for entry in constraint_payloads]
    plotted_y = activity_y + [entry["y"] for entry in constraint_payloads]

    figure = go.Figure(edge_traces + activity_traces + constraint_traces)
    figure.update_layout(
        title=title,
        plot_bgcolor="white",
        xaxis=dict(
            visible=True,
            title="Activity Frequency (log10(freq + 1))",
            showgrid=True,
            zeroline=False,
            range=_axis_range(plotted_x),
        ),
        yaxis=dict(
            visible=True,
            title="Score",
            showgrid=True,
            zeroline=False,
            range=_axis_range(plotted_y),
        ),
        width=width,
        height=height,
        margin=dict(l=60, r=220, t=50, b=60),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
        ),
    )
    return figure


def plot_compact_provex(
    graph: nx.DiGraph,
    activity_freq: Dict,
    width: int = 1100,
    height: int = 700,
    title: str = "ProVEx Compact View",
    start_activities: list[str] | set[str] | None = None,
    end_activities: list[str] | set[str] | None = None,
):
    """Create a denser, paper-oriented ProVEx rendering without explicit axes."""

    go = require_plotly()

    if not graph.nodes:
        return go.Figure()

    positions = compute_quantitative_layout(
        graph,
        activity_freq=activity_freq,
        width=width,
        height=height,
    )
    positions = _post_process_positions(graph, positions)
    (
        edge_traces,
        activity_traces,
        constraint_traces,
        _constraint_payloads,
        _activity_x,
        _activity_y,
    ) = _build_plot_traces(
        graph,
        positions,
        activity_freq=activity_freq,
        include_coordinates_in_hover=False,
        start_activities=set(start_activities or []),
        end_activities=set(end_activities or []),
    )

    figure = go.Figure(edge_traces + activity_traces + constraint_traces)
    figure.update_layout(
        title=title,
        plot_bgcolor="white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        width=width,
        height=height,
        margin=dict(l=20, r=220, t=50, b=20),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
        ),
    )
    return figure


def plot_compact_axes_provex(
    graph: nx.DiGraph,
    activity_freq: Dict,
    width: int = 1100,
    height: int = 700,
    title: str = "ProVEx Compact Axes View",
    start_activities: list[str] | set[str] | None = None,
    end_activities: list[str] | set[str] | None = None,
):
    """Create a dense packed ProVEx rendering while keeping reference axes visible."""

    go = require_plotly()

    if not graph.nodes:
        return go.Figure()

    positions = compute_quantitative_layout(
        graph,
        activity_freq=activity_freq,
        width=width,
        height=height,
    )
    positions = _post_process_positions(graph, positions)
    (
        edge_traces,
        activity_traces,
        constraint_traces,
        constraint_payloads,
        activity_x,
        activity_y,
    ) = _build_plot_traces(
        graph,
        positions,
        activity_freq=activity_freq,
        include_coordinates_in_hover=False,
        start_activities=set(start_activities or []),
        end_activities=set(end_activities or []),
    )

    plotted_x = activity_x + [entry["x"] for entry in constraint_payloads]
    plotted_y = activity_y + [entry["y"] for entry in constraint_payloads]

    figure = go.Figure(edge_traces + activity_traces + constraint_traces)
    figure.update_layout(
        title=title,
        plot_bgcolor="white",
        xaxis=dict(
            visible=True,
            title="Activity Frequency",
            showgrid=True,
            zeroline=False,
            range=_axis_range(plotted_x),
        ),
        yaxis=dict(
            visible=True,
            title="Score",
            showgrid=True,
            zeroline=False,
            range=_axis_range(plotted_y),
        ),
        width=width,
        height=height,
        margin=dict(l=60, r=220, t=50, b=60),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
        ),
    )
    return figure
