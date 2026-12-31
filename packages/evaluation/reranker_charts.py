"""Pure-stdlib SVG scientific chart generator for Phase 3.4 reranking evaluation.

Produces publication-ready, sanitized SVG charts (titles, axis labels, legends,
sample sizes ``n``, and ``Provisional qrels_v3`` annotations) with zero external
plotting dependencies and zero confidential patent text.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

_BG = "#ffffff"
_GRID = "#e5e7eb"
_AXIS = "#374151"
_TEXT = "#111827"
_MUTED = "#6b7280"
_BASE_COLOR = "#64748b"
_RERANK_COLOR = "#2563eb"
_POS_COLOR = "#059669"
_NEG_COLOR = "#dc2626"
_TIE_COLOR = "#9ca3af"
_ACCENT_COLOR = "#d97706"
_FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif"


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{_FONT}">',
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>',
        f'<text x="36" y="34" font-size="18" font-weight="700" fill="{_TEXT}">{escape(title)}</text>',
        f'<text x="36" y="54" font-size="12" fill="{_MUTED}">{escape(subtitle)}</text>',
    ]


def _svg_close(lines: list[str]) -> str:
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _write_svg(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _grouped_metric_chart(
    *,
    title: str,
    subtitle: str,
    configs: Sequence[str],
    series_pairs: Sequence[tuple[str, Mapping[str, float | None], Mapping[str, float | None]]],
    output_path: Path,
) -> Path:
    """Render side-by-side baseline vs BGE-Reranker-v2-M3 bar chart across metrics."""
    width, height = 980, 440
    left, right, top, bottom = 68, 28, 92, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    lines = _svg_open(width, height, title, subtitle)

    # Legend
    lx = width - 310
    lines.append(f'<rect x="{lx}" y="22" width="14" height="14" rx="2" fill="{_BASE_COLOR}"/>')
    lines.append(f'<text x="{lx + 20}" y="33" font-size="12" fill="{_TEXT}">Baseline (No Rerank)</text>')
    lines.append(f'<rect x="{lx + 155}" y="22" width="14" height="14" rx="2" fill="{_RERANK_COLOR}"/>')
    lines.append(f'<text x="{lx + 175}" y="33" font-size="12" fill="{_TEXT}">+ BGE-M3</text>')

    # Horizontal grid 0.0 -> 1.0
    for step in range(6):
        val = step * 0.2
        y = top + plot_h - val * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{_MUTED}">{val:.1f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')

    num_metrics = max(1, len(series_pairs))
    metric_w = plot_w / float(num_metrics)
    num_cfgs = max(1, len(configs))

    for m_idx, (metric_label, base_map, rr_map) in enumerate(series_pairs):
        mx0 = left + m_idx * metric_w + 14
        usable_w = max(20.0, metric_w - 28.0)
        group_w = usable_w / float(num_cfgs)
        bar_w = max(6.0, (group_w - 10.0) / 2.0)

        for c_idx, cfg in enumerate(configs):
            gx = mx0 + c_idx * group_w + 3
            bv = float(base_map.get(cfg) or 0.0)
            rv = float(rr_map.get(cfg) or 0.0)
            bh = max(0.0, min(1.0, bv)) * plot_h
            rh = max(0.0, min(1.0, rv)) * plot_h
            by = top + plot_h - bh
            ry = top + plot_h - rh
            lines.append(f'<rect x="{gx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{_BASE_COLOR}"/>')
            lines.append(f'<rect x="{gx + bar_w + 2:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" height="{rh:.1f}" rx="2" fill="{_RERANK_COLOR}"/>')
            lines.append(f'<text x="{gx + bar_w:.1f}" y="{by - 4:.1f}" font-size="8.5" text-anchor="middle" fill="{_MUTED}">{bv:.2f}</text>')
            lines.append(f'<text x="{gx + bar_w + 2 + bar_w / 2:.1f}" y="{ry - 14 if abs(by - ry) < 10 else ry - 4:.1f}" font-size="8.5" text-anchor="middle" fill="{_RERANK_COLOR}">{rv:.2f}</text>')
            short_cfg = cfg.replace("hybrid_embeddinggemma", "H-Gemma").replace("hybrid_qwen3", "H-Qwen").replace("bm25", "BM25").replace("qwen3", "Qwen3")
            lines.append(f'<text x="{gx + bar_w:.1f}" y="{top + plot_h + 16}" font-size="9.5" text-anchor="middle" fill="{_MUTED}">{escape(short_cfg)}</text>')

        lines.append(f'<text x="{left + m_idx * metric_w + metric_w / 2:.1f}" y="{top + plot_h + 40}" font-size="12" font-weight="600" text-anchor="middle" fill="{_TEXT}">{escape(metric_label)}</text>')

    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="12" text-anchor="middle" fill="{_AXIS}" transform="rotate(-90 18 {top + plot_h / 2:.1f})">Score (0.0 – 1.0)</text>')
    return _write_svg(output_path, _svg_close(lines))


def _delta_bar_chart(
    *,
    title: str,
    subtitle: str,
    items: Sequence[tuple[str, float]],
    output_path: Path,
    x_label: str = "Δ nDCG@10 (Reranked − Baseline)",
) -> Path:
    width, height = 900, max(320, 120 + len(items) * 42)
    left, right, top, bottom = 240, 64, 82, 54
    plot_w = width - left - right
    plot_h = height - top - bottom
    lines = _svg_open(width, height, title, subtitle)

    max_abs = max((abs(v) for _, v in items), default=0.05)
    bound = max(0.05, max_abs * 1.25)
    zero_x = left + plot_w / 2.0

    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        val = frac * bound
        x = zero_x + (val / bound) * (plot_w / 2.0)
        stroke = _AXIS if frac == 0.0 else _GRID
        sw = 1.4 if frac == 0.0 else 1.0
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" font-size="10.5" text-anchor="middle" fill="{_MUTED}">{val:+.3f}</text>')

    row_h = plot_h / float(max(1, len(items)))
    for idx, (label, val) in enumerate(items):
        cy = top + idx * row_h + row_h / 2.0
        bar_h = min(24.0, row_h * 0.62)
        bw = (abs(val) / bound) * (plot_w / 2.0)
        bx = zero_x if val >= 0 else zero_x - bw
        color = _POS_COLOR if val >= 0 else _NEG_COLOR
        lines.append(f'<text x="{left - 12}" y="{cy + 4:.1f}" font-size="11.5" text-anchor="end" fill="{_TEXT}">{escape(label)}</text>')
        lines.append(f'<rect x="{bx:.1f}" y="{cy - bar_h / 2:.1f}" width="{max(1.5, bw):.1f}" height="{bar_h:.1f}" rx="2" fill="{color}"/>')
        tx = bx + bw + 6 if val >= 0 else bx - 6
        anchor = "start" if val >= 0 else "end"
        lines.append(f'<text x="{tx:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="600" text-anchor="{anchor}" fill="{color}">{val:+.4f}</text>')

    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" font-size="11.5" text-anchor="middle" fill="{_AXIS}">{escape(x_label)}</text>')
    return _write_svg(output_path, _svg_close(lines))


def _wins_losses_ties_chart(
    *,
    title: str,
    subtitle: str,
    rows: Sequence[tuple[str, int, int, int]],
    output_path: Path,
) -> Path:
    width, height = 860, max(300, 120 + len(rows) * 44)
    left, right, top, bottom = 240, 48, 86, 56
    plot_w = width - left - right
    plot_h = height - top - bottom
    lines = _svg_open(width, height, title, subtitle)

    lx = width - 290
    for offset, color, label in ((0, _POS_COLOR, "Wins"), (90, _TIE_COLOR, "Ties"), (170, _NEG_COLOR, "Losses")):
        lines.append(f'<rect x="{lx + offset}" y="22" width="14" height="14" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + offset + 20}" y="33" font-size="12" fill="{_TEXT}">{label}</text>')

    row_h = plot_h / float(max(1, len(rows)))
    for idx, (label, wins, ties, losses) in enumerate(rows):
        total = max(1, wins + ties + losses)
        cy = top + idx * row_h + row_h / 2.0
        bar_h = min(24.0, row_h * 0.62)
        lines.append(f'<text x="{left - 12}" y="{cy + 4:.1f}" font-size="11" text-anchor="end" fill="{_TEXT}">{escape(label)}</text>')
        x = left
        for cnt, color in ((wins, _POS_COLOR), (ties, _TIE_COLOR), (losses, _NEG_COLOR)):
            w = (cnt / float(total)) * plot_w
            if w > 0:
                lines.append(f'<rect x="{x:.1f}" y="{cy - bar_h / 2:.1f}" width="{w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
                if w >= 24:
                    lines.append(f'<text x="{x + w / 2:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#ffffff">{cnt}</text>')
                x += w
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" font-size="11.5" text-anchor="middle" fill="{_AXIS}">Share of Evaluated Queries (nDCG@10)</text>')
    return _write_svg(output_path, _svg_close(lines))


def _depth_sensitivity_chart(
    *,
    title: str,
    subtitle: str,
    depths: Sequence[int],
    series: Mapping[str, Sequence[float | None]],
    output_path: Path,
) -> Path:
    width, height = 860, 400
    left, right, top, bottom = 72, 180, 86, 66
    plot_w = width - left - right
    plot_h = height - top - bottom
    lines = _svg_open(width, height, title, subtitle)

    all_vals = [float(v) for seq in series.values() for v in seq if v is not None]
    ymin = max(0.0, (min(all_vals) if all_vals else 0.5) - 0.05)
    ymax = min(1.0, (max(all_vals) if all_vals else 0.9) + 0.05)
    if ymax <= ymin:
        ymin, ymax = 0.0, 1.0

    for step in range(5):
        val = ymin + (ymax - ymin) * (step / 4.0)
        y = top + plot_h - ((val - ymin) / (ymax - ymin)) * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10.5" text-anchor="end" fill="{_MUTED}">{val:.3f}</text>')

    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')

    xs = [left + (i / float(max(1, len(depths) - 1))) * plot_w for i in range(len(depths))]
    for x, d in zip(xs, depths):
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 20}" font-size="11" text-anchor="middle" fill="{_AXIS}">Top-{d}</text>')

    palette = [_RERANK_COLOR, _POS_COLOR, _ACCENT_COLOR, _NEG_COLOR]
    for s_idx, (label, vals) in enumerate(series.items()):
        color = palette[s_idx % len(palette)]
        pts = []
        for x, v in zip(xs, vals):
            if v is not None:
                y = top + plot_h - ((float(v) - ymin) / (ymax - ymin)) * plot_h
                pts.append((x, y, float(v)))
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
        for x, y, v in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
            lines.append(f'<text x="{x:.1f}" y="{y - 9:.1f}" font-size="9.5" text-anchor="middle" fill="{color}">{v:.3f}</text>')
        ly = top + 20 + s_idx * 24
        lines.append(f'<line x1="{left + plot_w + 18}" y1="{ly}" x2="{left + plot_w + 38}" y2="{ly}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{left + plot_w + 44}" y="{ly + 4:.1f}" font-size="11" fill="{_TEXT}">{escape(label)}</text>')

    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" font-size="11.5" text-anchor="middle" fill="{_AXIS}">Reranked Prefix Depth (Tail Preserves Original Order; Proportional Scoring Cost)</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="11.5" text-anchor="middle" fill="{_AXIS}" transform="rotate(-90 18 {top + plot_h / 2:.1f})">nDCG@10</text>')
    return _write_svg(output_path, _svg_close(lines))


def _simple_bar_comparison_chart(
    *,
    title: str,
    subtitle: str,
    items: Sequence[tuple[str, float, str]],
    y_label: str,
    output_path: Path,
    value_fmt: str = "{:.2f}",
) -> Path:
    width, height = 760, 380
    left, right, top, bottom = 72, 32, 86, 68
    plot_w = width - left - right
    plot_h = height - top - bottom
    lines = _svg_open(width, height, title, subtitle)

    max_v = max((v for _, v, _ in items), default=1.0)
    top_v = max(1.0, max_v * 1.2)
    for step in range(5):
        val = top_v * (step / 4.0)
        y = top + plot_h - (val / top_v) * plot_h
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10.5" text-anchor="end" fill="{_MUTED}">{value_fmt.format(val)}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{_AXIS}" stroke-width="1.2"/>')

    slot = plot_w / float(max(1, len(items)))
    bw = min(68.0, slot * 0.56)
    for i, (label, val, color) in enumerate(items):
        cx = left + i * slot + slot / 2.0
        bh = (val / top_v) * plot_h
        by = top + plot_h - bh
        lines.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" font-size="11" font-weight="600" text-anchor="middle" fill="{color}">{value_fmt.format(val)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{top + plot_h + 20}" font-size="10.5" text-anchor="middle" fill="{_TEXT}">{escape(label)}</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="11.5" text-anchor="middle" fill="{_AXIS}" transform="rotate(-90 18 {top + plot_h / 2:.1f})">{escape(y_label)}</text>')
    return _write_svg(output_path, _svg_close(lines))


def generate_phase34_charts(
    *,
    summary: Mapping[str, Any],
    output_dir: Path,
) -> list[str]:
    """Generate all Phase 3.4 sanitized SVG visualizations under ``output_dir``."""
    charts_dir = Path(output_dir)
    created: list[str] = []

    def _extract_metric_series(task_block: Mapping[str, Any], configs: Sequence[str], k: str, key: str) -> tuple[dict[str, float | None], dict[str, float | None]]:
        base_m: dict[str, float | None] = {}
        rr_m: dict[str, float | None] = {}
        for cfg in configs:
            pair = (task_block.get("configs") or {}).get(cfg) or {}
            base_m[cfg] = (((pair.get("baseline") or {}).get("overall") or {}).get("metrics") or {}).get(k, {}).get(key)
            rr_m[cfg] = (((pair.get("reranked") or {}).get("overall") or {}).get("metrics") or {}).get(k, {}).get(key)
        return base_m, rr_m

    # 1. Patent-level before/after
    p_block = summary.get("patent_level_controlled") or {}
    p_cfgs = list((p_block.get("configs") or {}).keys())
    if p_cfgs:
        p_n = ((p_block.get("configs") or {})[p_cfgs[0]].get("baseline") or {}).get("overall", {}).get("queries_total", 0)
        p_series = [
            ("nDCG@10", *_extract_metric_series(p_block, p_cfgs, "10", "nDCG@10")),
            ("P@10", *_extract_metric_series(p_block, p_cfgs, "10", "P@10")),
            ("Recall@20", *_extract_metric_series(p_block, p_cfgs, "20", "R@20")),
            ("MRR@10", *_extract_metric_series(p_block, p_cfgs, "10", "MRR@10")),
        ]
        created.append(str(_grouped_metric_chart(
            title="Patent-Level Retrieval: Before vs After BGE-Reranker-v2-M3",
            subtitle=f"Controlled expert queries (n={p_n}), all_elements representation, provisional retrieval_qrels_v3",
            configs=p_cfgs, series_pairs=p_series, output_path=charts_dir / "patent_before_after_metrics.svg",
        )))

    # 2. Element-level before/after
    e_block = summary.get("element_level") or {}
    e_cfgs = list((e_block.get("configs") or {}).keys())
    if e_cfgs:
        e_n = ((e_block.get("configs") or {})[e_cfgs[0]].get("baseline") or {}).get("overall", {}).get("queries_total", 0)
        e_series = [
            ("nDCG@10", *_extract_metric_series(e_block, e_cfgs, "10", "nDCG@10")),
            ("P@10", *_extract_metric_series(e_block, e_cfgs, "10", "P@10")),
            ("Recall@20", *_extract_metric_series(e_block, e_cfgs, "20", "R@20")),
            ("MRR@10", *_extract_metric_series(e_block, e_cfgs, "10", "MRR@10")),
        ]
        created.append(str(_grouped_metric_chart(
            title="Element-Level Retrieval: Before vs After BGE-Reranker-v2-M3",
            subtitle=f"Frozen element queries (n={e_n}), name_only representation, provisional retrieval_qrels_v3",
            configs=e_cfgs, series_pairs=e_series, output_path=charts_dir / "element_before_after_metrics.svg",
        )))

    # 3. Element category delta (primary E3 vs E4: hybrid_qwen3)
    cat_rows = summary.get("element_primary_category_deltas") or []
    if cat_rows:
        items = [(str(r["category"]), float(r["ndcg10_delta"])) for r in cat_rows if r.get("ndcg10_delta") is not None]
        if items:
            created.append(str(_delta_bar_chart(
                title="Element-Level Category Δ nDCG@10 (Qwen3+BM25 RRF + BGE vs RRF)",
                subtitle="Frozen element query categories, name_only representation, provisional retrieval_qrels_v3",
                items=items, output_path=charts_dir / "element_category_ndcg10_delta.svg",
            )))

    # 4. Wins / losses / ties
    wlt_rows = []
    for task_label, key in (("Patent", "patent_level_controlled"), ("Element", "element_level")):
        changes = ((summary.get("ranking_changes") or {}).get(key) or {})
        for cfg_name, info in changes.items():
            wlt = info.get("ndcg10_wins_losses_ties") or {}
            wlt_rows.append((f"{task_label}: {cfg_name}", int(wlt.get("wins", 0)), int(wlt.get("ties", 0)), int(wlt.get("losses", 0))))
    if wlt_rows:
        created.append(str(_wins_losses_ties_chart(
            title="Query-Level Wins / Ties / Losses (nDCG@10)",
            subtitle="Before vs After BGE-Reranker-v2-M3 across identical Top-50 pools (provisional retrieval_qrels_v3)",
            rows=wlt_rows, output_path=charts_dir / "query_wins_losses_ties.svg",
        )))

    # 5. Depth sensitivity
    depth_doc = summary.get("depth_sensitivity") or {}
    depths = list(depth_doc.get("depths") or ())
    if depths:
        series_map: dict[str, list[float | None]] = {}
        p_d = (depth_doc.get("patent_level_controlled") or {}).get("hybrid_embeddinggemma") or {}
        e_d = (depth_doc.get("element_level") or {}).get("hybrid_qwen3") or {}
        if p_d:
            series_map["Patent: H3 + BGE"] = [((p_d.get(str(d)) or {}).get("nDCG@10")) for d in depths]
        if e_d:
            series_map["Element: H1 + BGE"] = [((e_d.get(str(d)) or {}).get("nDCG@10")) for d in depths]
        if series_map:
            created.append(str(_depth_sensitivity_chart(
                title="Reranking Depth Sensitivity: nDCG@10 vs Prefix Depth",
                subtitle="Reuses scored Top-50 pool (offline prefix experiment; tail retains original relative order)",
                depths=depths, series=series_map, output_path=charts_dir / "depth_sensitivity_quality_cost.svg",
            )))

    # 6. Latency distribution summary (median / P95)
    perf = summary.get("performance") or {}
    lat_items: list[tuple[str, float, str]] = []
    for label, pkey, color in (
        ("Patent Cold Med", "patent_level", _RERANK_COLOR),
        ("Element Cold Med", "element_level", _POS_COLOR),
    ):
        med = ((perf.get(pkey) or {}).get("cold_remote_embedding_seconds") or {}).get("median")
        p95 = ((perf.get(pkey) or {}).get("cold_remote_embedding_seconds") or {}).get("p95")
        if med is not None:
            lat_items.append((label, float(med), color))
        if p95 is not None:
            lat_items.append((label.replace("Med", "P95"), float(p95), _ACCENT_COLOR))
    if lat_items:
        created.append(str(_simple_bar_comparison_chart(
            title="Uncached Reranker Batch Latency (Median & P95 per Query)",
            subtitle="Remote HTTP round-trip seconds for Top-50 scoring on active GPU endpoint (not full online RAG latency)",
            items=lat_items, y_label="Seconds / Query", output_path=charts_dir / "latency_distribution.svg",
            value_fmt="{:.3f}",
        )))

    # 7. Cache reuse & deduplication savings
    wl = summary.get("workload_summary") or {}
    total_req = int(wl.get("combined_total_requested") or 0)
    unique_p = int(wl.get("combined_unique_pairs") or 0)
    reused_p = int(wl.get("combined_cache_reuse") or 0)
    if total_req > 0:
        created.append(str(_simple_bar_comparison_chart(
            title="Pair Deduplication & Score Cache Reuse Savings",
            subtitle=f"Combined Patent + Element Top-50 workload ({round(100.0 * reused_p / total_req, 1)}% requests served from cache)",
            items=[
                ("Requested Pairs", float(total_req), _BASE_COLOR),
                ("Unique Scored", float(unique_p), _RERANK_COLOR),
                ("Cache Reused", float(reused_p), _POS_COLOR),
            ],
            y_label="Query-Candidate Pairs", output_path=charts_dir / "cache_reuse_savings.svg",
            value_fmt="{:.0f}",
        )))

    return created
