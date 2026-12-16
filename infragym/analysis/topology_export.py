"""Export hierarchical Model topologies (Mermaid / DOT) and pure-SVG profile charts."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction

from infragym.core.events import Span, time


def _safe_id(prefix: str, raw: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    return f"{prefix}_{cleaned}"


def _escape_mermaid(text: str) -> str:
    return text.replace('"', "'")


def _escape_dot(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _resolve_collapsed(actor: str, collapsed: tuple[str, ...]) -> str:
    for sub in collapsed:
        if actor == sub or actor.startswith(sub + "/"):
            return sub
    return actor


def _hierarchy_for(document: Mapping) -> dict[str, dict]:
    hier = document.get("metadata", {}).get("hierarchy")
    if isinstance(hier, dict):
        return hier
    return {}


def _selected_resources(document: Mapping, mode: bool | str) -> list[str]:
    if mode in (False, None, "none"):
        return []
    users: dict[str, set[str]] = defaultdict(set)
    for actor, spec in document["components"].items():
        for res in spec.get("bind", {}).values():
            users[res].add(actor)
    if mode == "all":
        return sorted(document["resources"])
    if mode == "shared":
        return sorted(res for res, owners in users.items() if len(owners) >= 2)
    if mode in (True, "bound"):
        return sorted(res for res, owners in users.items() if len(owners) >= 1)
    raise ValueError("show_resources must be True, False, 'bound', 'shared', 'all', or 'none'")


def _effective_collapse(hierarchy: Mapping[str, dict], collapse: Iterable[str]) -> tuple[str, ...]:
    requested = sorted({str(c) for c in collapse})
    # Keep outermost collapsed ancestor when both parent and child are requested.
    effective: list[str] = []
    for item in requested:
        if item not in hierarchy:
            raise ValueError(f"unknown subsystem to collapse: {item!r}")
        if not any(item.startswith(parent + "/") for parent in effective):
            effective.append(item)
    return tuple(effective)


def _count_descendants(sub: str, components: Mapping) -> int:
    prefix = sub + "/"
    return sum(1 for actor in components if actor.startswith(prefix))


def export_mermaid(
    document: Mapping,
    *,
    collapse: Iterable[str] = (),
    show_resources: bool | str = "bound",
) -> str:
    """Render a Model document as a hierarchical Mermaid flowchart LR."""
    hierarchy = _hierarchy_for(document)
    collapsed = _effective_collapse(hierarchy, collapse)
    components = document["components"]
    resources = document["resources"]
    shown_res = set(_selected_resources(document, show_resources))

    lines = ["flowchart LR"]
    emitted_nodes: set[str] = set()

    def node_label(actor: str) -> str:
        spec = components[actor]
        short = actor.rsplit("/", 1)[-1]
        return _escape_mermaid(f"{short} ({spec['type']})")

    def emit_subgraph(sub: str, indent: str) -> None:
        info = hierarchy[sub]
        sid = _safe_id("sub", sub)
        tmpl = info.get("template") or "subsystem"
        short = sub.rsplit("/", 1)[-1]
        if sub in collapsed:
            count = _count_descendants(sub, components)
            label = _escape_mermaid(f"{short} [{tmpl} · {count} blocks]")
            lines.append(f'{indent}{sid}["{label}"]')
            emitted_nodes.add(sub)
            return

        # Skip pure-resource subsystems if none of their resources are shown and they have no blocks.
        has_blocks = _count_descendants(sub, components) > 0
        sub_res = [r for r in info.get("resources", ()) if r in shown_res]
        if not has_blocks and not sub_res and not info.get("subsystems"):
            return

        title = _escape_mermaid(f"{short} · @{tmpl}")
        lines.append(f'{indent}subgraph {sid}["{title}"]')
        for actor in info.get("components", ()):
            if actor in components:
                nid = _safe_id("n", actor)
                lines.append(f'{indent}    {nid}["{node_label(actor)}"]')
                emitted_nodes.add(actor)
        for res in sub_res:
            rspec = resources[res]
            rid = _safe_id("r", res)
            rlabel = _escape_mermaid(
                f"{res.rsplit('/', 1)[-1]}: {rspec['capacity']} {rspec['unit']}"
            )
            lines.append(f'{indent}    {rid}[("{rlabel}")]')
            emitted_nodes.add(f"res:{res}")
        for child_sub in info.get("subsystems", ()):
            emit_subgraph(child_sub, indent + "    ")
        lines.append(f"{indent}end")

    # Emit top-level subsystems first.
    for sub in sorted(k for k, info in hierarchy.items() if info.get("parent") is None):
        emit_subgraph(sub, "    ")

    # Emit top-level non-subsystem components.
    for actor in sorted(components):
        resolved = _resolve_collapsed(actor, collapsed)
        if resolved not in emitted_nodes:
            nid = _safe_id("n", actor)
            lines.append(f'    {nid}["{node_label(actor)}"]')
            emitted_nodes.add(actor)

    # Emit remaining shown resources outside rendered subgraphs.
    for res in sorted(shown_res):
        if f"res:{res}" not in emitted_nodes:
            rspec = resources[res]
            rid = _safe_id("r", res)
            rlabel = _escape_mermaid(f"{res}: {rspec['capacity']} {rspec['unit']}")
            lines.append(f'    {rid}[("{rlabel}")]')
            emitted_nodes.add(f"res:{res}")

    # Emit directed port links (deduplicating internal collapsed edges).
    seen_edges: set[tuple[str, str, str]] = set()
    for link in document["links"]:
        src_actor, src_port = link[0].split(".")
        dst_actor, dst_port = link[1].split(".")
        src_node = _resolve_collapsed(src_actor, collapsed)
        dst_node = _resolve_collapsed(dst_actor, collapsed)
        if src_node == dst_node and src_node in collapsed:
            continue
        src_id = _safe_id("sub" if src_node in collapsed else "n", src_node)
        dst_id = _safe_id("sub" if dst_node in collapsed else "n", dst_node)
        label = _escape_mermaid(f"{src_port} -> {dst_port}")
        edge_key = (src_id, dst_id, label)
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            lines.append(f'    {src_id} -->|"{label}"| {dst_id}')

    # Emit dashed shared physical resource binding edges.
    seen_res_edges: set[tuple[str, str, str]] = set()
    for actor in sorted(components):
        node = _resolve_collapsed(actor, collapsed)
        nid = _safe_id("sub" if node in collapsed else "n", node)
        for role, res in sorted(components[actor].get("bind", {}).items()):
            if res not in shown_res:
                continue
            rid = _safe_id("r", res)
            key = (nid, rid, role)
            if key not in seen_res_edges:
                seen_res_edges.add(key)
                lines.append(f'    {nid} -.->|"{_escape_mermaid(role)}"| {rid}')

    return "\n".join(lines) + "\n"


def export_dot(
    document: Mapping,
    *,
    collapse: Iterable[str] = (),
    show_resources: bool | str = "bound",
) -> str:
    """Render a Model document as a hierarchical Graphviz DOT digraph."""
    hierarchy = _hierarchy_for(document)
    collapsed = _effective_collapse(hierarchy, collapse)
    components = document["components"]
    resources = document["resources"]
    shown_res = set(_selected_resources(document, show_resources))

    lines = ["digraph infragym {", "    rankdir=LR;", '    node [shape=box, fontname="Helvetica"];']
    emitted_nodes: set[str] = set()

    def node_label(actor: str) -> str:
        spec = components[actor]
        short = actor.rsplit("/", 1)[-1]
        return _escape_dot(f"{short}\n{spec['type']}")

    def emit_cluster(sub: str, indent: str) -> None:
        info = hierarchy[sub]
        sid = _safe_id("sub", sub)
        tmpl = info.get("template") or "subsystem"
        short = sub.rsplit("/", 1)[-1]
        if sub in collapsed:
            count = _count_descendants(sub, components)
            label = _escape_dot(f"{short}\n@{tmpl} ({count} blocks)")
            lines.append(
                f'{indent}{sid} [label="{label}", style="rounded,filled", fillcolor="#eef4ff"];'
            )
            emitted_nodes.add(sub)
            return

        has_blocks = _count_descendants(sub, components) > 0
        sub_res = [r for r in info.get("resources", ()) if r in shown_res]
        if not has_blocks and not sub_res and not info.get("subsystems"):
            return

        title = _escape_dot(f"{short} (@{tmpl})")
        lines.append(f"{indent}subgraph cluster_{sid} {{")
        lines.append(f'{indent}    label="{title}";')
        for actor in info.get("components", ()):
            if actor in components:
                nid = _safe_id("n", actor)
                lines.append(f'{indent}    {nid} [label="{node_label(actor)}"];')
                emitted_nodes.add(actor)
        for res in sub_res:
            rspec = resources[res]
            rid = _safe_id("r", res)
            rlabel = _escape_dot(f"{res.rsplit('/', 1)[-1]}\n{rspec['capacity']} {rspec['unit']}")
            lines.append(f'{indent}    {rid} [label="{rlabel}", shape=cylinder, style=dashed];')
            emitted_nodes.add(f"res:{res}")
        for child_sub in info.get("subsystems", ()):
            emit_cluster(child_sub, indent + "    ")
        lines.append(f"{indent}}}")

    for sub in sorted(k for k, info in hierarchy.items() if info.get("parent") is None):
        emit_cluster(sub, "    ")

    for actor in sorted(components):
        resolved = _resolve_collapsed(actor, collapsed)
        if resolved not in emitted_nodes:
            nid = _safe_id("n", actor)
            lines.append(f'    {nid} [label="{node_label(actor)}"];')
            emitted_nodes.add(actor)

    for res in sorted(shown_res):
        if f"res:{res}" not in emitted_nodes:
            rspec = resources[res]
            rid = _safe_id("r", res)
            rlabel = _escape_dot(f"{res}\n{rspec['capacity']} {rspec['unit']}")
            lines.append(f'    {rid} [label="{rlabel}", shape=cylinder, style=dashed];')
            emitted_nodes.add(f"res:{res}")

    seen_edges: set[tuple[str, str, str]] = set()
    for link in document["links"]:
        src_actor, src_port = link[0].split(".")
        dst_actor, dst_port = link[1].split(".")
        src_node = _resolve_collapsed(src_actor, collapsed)
        dst_node = _resolve_collapsed(dst_actor, collapsed)
        if src_node == dst_node and src_node in collapsed:
            continue
        src_id = _safe_id("sub" if src_node in collapsed else "n", src_node)
        dst_id = _safe_id("sub" if dst_node in collapsed else "n", dst_node)
        label = _escape_dot(f"{src_port} -> {dst_port}")
        edge_key = (src_id, dst_id, label)
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            lines.append(f'    {src_id} -> {dst_id} [label="{label}"];')

    seen_res_edges: set[tuple[str, str, str]] = set()
    for actor in sorted(components):
        node = _resolve_collapsed(actor, collapsed)
        nid = _safe_id("sub" if node in collapsed else "n", node)
        for role, res in sorted(components[actor].get("bind", {}).items()):
            if res not in shown_res:
                continue
            rid = _safe_id("r", res)
            key = (nid, rid, role)
            if key not in seen_res_edges:
                seen_res_edges.add(key)
                lines.append(f'    {nid} -> {rid} [label="{_escape_dot(role)}", style=dashed];')

    lines.append("}")
    return "\n".join(lines) + "\n"


_PALETTE = (
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#64748b",
)


def export_profile_svg(
    spans: Iterable[Span],
    scopes: Mapping[str, str] | None = None,
    *,
    title: str = "InfraGYM Timeline Profile",
    width: int = 960,
) -> str:
    """Render a self-contained SVG timeline swimlane grouped by (scope, stage)."""
    scope_map = dict(scopes or {})
    rows: dict[tuple[str, str], list[tuple[Fraction, Fraction, str]]] = defaultdict(list)
    stages_seen: list[str] = []
    max_end = Fraction(0)

    for span in spans:
        parts = span.activity_id.split(":")
        actor = parts[0] if len(parts) >= 3 else span.activity_id
        stage = parts[2] if len(parts) >= 3 else "activity"
        job = parts[1] if len(parts) >= 3 else span.activity_id
        scope = scope_map.get(actor, actor)
        start, end = time(span.start), time(span.end)
        if end > max_end:
            max_end = end
        rows[(scope, stage)].append((start, end, job))
        if stage not in stages_seen:
            stages_seen.append(stage)

    stage_colors = {st: _PALETTE[i % len(_PALETTE)] for i, st in enumerate(stages_seen)}
    ordered_lanes = sorted(rows)
    left_pad, right_pad, top_pad, row_h, bar_h = 210, 30, 58, 26, 16
    plot_w = max(200, width - left_pad - right_pad)
    height = top_pad + max(1, len(ordered_lanes)) * row_h + 46
    denom = float(max_end) if max_end > 0 else 1.0

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="16" y="26" font-size="15" font-weight="600" fill="#111827">'
        f"{html.escape(title)}</text>",
    ]

    # Stage color legend.
    lx = 16
    for stage in stages_seen:
        color = stage_colors[stage]
        out.append(f'  <rect x="{lx}" y="36" width="10" height="10" rx="2" fill="{color}"/>')
        out.append(
            f'  <text x="{lx + 14}" y="45" font-size="11" fill="#374151">'
            f"{html.escape(stage)}</text>"
        )
        lx += 24 + len(stage) * 7

    # Vertical grid & time ticks.
    for step in range(5):
        frac = step / 4
        x = left_pad + frac * plot_w
        t_val = denom * frac
        out.append(
            f'  <line x1="{x:.1f}" y1="{top_pad - 6}" x2="{x:.1f}" '
            f'y2="{height - 28}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{x:.1f}" y="{height - 12}" text-anchor="middle" '
            f'font-size="10" fill="#6b7280">{t_val:.1f} ns</text>'
        )

    # Swimlane rows and span bars.
    for idx, (scope, stage) in enumerate(ordered_lanes):
        y = top_pad + idx * row_h
        color = stage_colors[stage]
        label = f"{scope} · {stage}"
        out.append(
            f'  <text x="{left_pad - 10}" y="{y + 13}" text-anchor="end" '
            f'font-size="11" fill="#1f2937">{html.escape(label)}</text>'
        )
        for start, end, job in rows[(scope, stage)]:
            x = left_pad + (float(start) / denom) * plot_w
            w = max(1.5, (float(end - start) / denom) * plot_w)
            tip = html.escape(f"{scope}/{stage} {job}: [{float(start):.1f}, {float(end):.1f}) ns")
            out.append(
                f'  <rect x="{x:.2f}" y="{y + 2}" width="{w:.2f}" height="{bar_h}" '
                f'rx="2" fill="{color}" opacity="0.88"><title>{tip}</title></rect>'
            )

    out.append("</svg>")
    return "\n".join(out) + "\n"
