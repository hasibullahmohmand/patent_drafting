"""Local static HTML view of an end-to-end run, plus previously saved experiment results.

The page shows each workflow step's actual output (no re-generation) and, in a separate section,
metrics read from saved ``model_comparison`` runs. Experiment metrics are labelled with their source
directory; judge scores there are provisional. Nothing is fetched from the network.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from agents.specification import SECTION_TITLES, SECTIONS
from models.env import REPO_ROOT

EXPERIMENTS = REPO_ROOT / "data" / "experiments" / "model_comparison"
METRIC_COLS = ("runs", "status_success", "element_f1", "hallucination_count", "evidence_verbatim_rate", "feature_correctness_proxy",
               "relationship_validity", "definition_faithfulness_proxy", "latency_s_mean", "output_tokens_mean", "judge_overall_mean")

CSS = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d1d1f;line-height:1.45}
h1{font-size:22px}h2{font-size:18px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}h3{font-size:15px;margin:16px 0 6px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}td,th{border:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#f4f4f6}.ok{color:#126b2f}.bad{color:#a3141c}.muted{color:#666;font-size:12px}.tag{display:inline-block;padding:1px 6px;border-radius:4px;background:#eef;font-size:12px}
pre{white-space:pre-wrap;background:#f7f7f9;padding:10px;border-radius:6px;font-size:13px}details{margin:6px 0}"""


def e(x) -> str:
    return html.escape("" if x is None else str(x))


def table(rows: list[dict], cols: list[str]) -> str:
    head = "".join(f"<th>{e(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{e(r.get(c))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def checks_html(checks: list[dict]) -> str:
    items = "".join(f"<li class={'ok' if c['passed'] else 'bad'}>{'✓' if c['passed'] else '✗'} {e(c['name'])}"
                    f"{'' if c['passed'] else ' — ' + e(json.dumps(c.get('details'), ensure_ascii=False))}</li>" for c in checks or [])
    return f"<ul>{items}</ul>"


def case_html(view: dict) -> str:
    s = view.get("state") or {}
    out = [f"<h2>{e(view['case_id'])} — <span class={'ok' if view['status'] == 'completed' else 'bad'}>{e(view['status'])}</span></h2>",
           f"<p class=muted>model {e(view['model_id'])} · wall {e(view['wall_seconds'])} s · trace {e(view['trace_id'])}</p>"]
    if view.get("error"):
        out.append(f"<pre class=bad>{e(view['error'])}</pre>")
    calls = s.get("calls") or []
    out.append("<h3>Model calls</h3>" + table([{**c, "attempts": len(c.get("attempts") or [])} for c in calls],
               ["agent", "prompt_version", "reasoning_effort", "status", "max_tokens", "budget_retry", "cache_hit", "finish_reason", "input_tokens",
                "output_tokens", "reasoning_tokens", "latency_s", "attempts"]))
    a = s.get("analysis") or {}
    out.append(f"<h3>1. Invention analysis</h3><p>Input role: <span class=tag>{e((s.get('input_document') or {}).get('role'))}</span> · "
               f"sections: {e(', '.join(a.get('sections') or []))}</p><details><summary>Prior-art text used</summary><pre>{e(a.get('prior_art_text'))}</pre></details>")
    ex = s.get("extraction") or {}
    if ex:
        out.append(f"<h3>2. Element extraction</h3><p>{e(ex.get('summary'))}</p>" + table(ex.get("elements") or [], ["id", "kind", "name", "ref", "term", "evidence"])
                   + f"<p>Excluded prior art: {e(', '.join(ex.get('excluded_prior_art') or []))}</p>"
                   + table(ex.get("technical_features") or [], ["id", "text", "elements"]) + table(ex.get("relationships") or [], ["source", "relation", "target"])
                   + f"<p class=muted>structural issues: {e(s.get('extraction_issues') or 'none')}</p>")
    r = s.get("retrieval") or {}
    if r:
        rows = [{"element": eid, "rank": h["rank"], "definition_id": h["definition_id"], "historical_name": h["element_name"], "score": h["score"],
                 "specific": ", ".join(h.get("specificity_markers") or []), "text": h["text"]} for eid, hits in r.get("by_element", {}).items() for h in hits[:3]]
        out.append(f"<h3>3. Contextual RAG ({e(r.get('method'))}, own family {e(r.get('family_excluded'))} excluded)</h3>"
                   + table(rows, ["element", "rank", "definition_id", "historical_name", "score", "specific", "text"]))
    rv = s.get("element_review") or {}
    if rv:
        out.append(f"<h3>4. Element approval</h3><p>policy <span class=tag>{e(rv.get('policy'))}</span> reviewer <span class=tag>{e(rv.get('reviewer'))}</span>"
                   f" · approved {e(rv.get('approved'))} · rejected {e(rv.get('rejected'))}</p>")
    d = s.get("definitions") or {}
    if d:
        out.append("<h3>5. Three alternative definitions (general vs case-specific knowledge kept apart)</h3>")
        for item in d.get("definitions") or []:
            gk = "".join(f"<li>{e(g.get('fact'))} <span class=muted>[{e(', '.join(g.get('sources') or []))}]</span></li>" for g in item.get("general_knowledge") or [])
            cf = "".join(f"<li>{e(c.get('fact'))} <span class=muted>«{e(c.get('evidence'))}»</span></li>" for c in item.get("case_facts") or [])
            alts = "".join(f"<li><b>{e(x.get('id'))}</b> ({e(x.get('style'))}){' ★' if x.get('id') == item.get('recommended') else ''}: {e(x.get('text'))}</li>"
                           for x in item.get("alternatives") or [])
            out.append(f"<p><b>{e(item.get('element_id'))}</b></p><table><tr><th>General knowledge (retrieved)</th><th>Case-specific knowledge</th></tr>"
                       f"<tr><td><ul>{gk}</ul></td><td><ul>{cf}</ul></td></tr></table><ul>{alts}</ul><p class=muted>AI reason: {e(item.get('reason'))}</p>")
        out.append(f"<p class=muted>structural issues: {e(s.get('definition_issues') or 'none')}</p>")
    ds = s.get("definition_selection") or {}
    if ds:
        out.append(f"<h3>6. Definition selection</h3><p>policy <span class=tag>{e(ds.get('policy'))}</span> reviewer <span class=tag>{e(ds.get('reviewer'))}</span></p>"
                   + table(s.get("selected_definitions") or [], ["id", "term", "ref", "definition_id", "style", "definition"]))
    rev = s.get("revision") or {}
    if rev:
        out.append("<h3>7a. Claims before critic revision</h3><pre>" + e("\n".join(f"{c['no']}. {c['text']}" for c in rev.get("claims_before") or [])) + "</pre>")
    if s.get("claims"):
        out.append(f"<h3>7. Claims{' (after one revision)' if rev else ''}</h3><pre>" + e("\n".join(f"{c['no']}. {c['text']}" for c in s["claims"])) + "</pre>"
                   + checks_html(s.get("claims_checks")))
    sp = s.get("specification") or {}
    if sp:
        body = "".join(f"<h4>{e(SECTION_TITLES[k])}</h4><pre>{e(json.dumps(sp.get(k), ensure_ascii=False, indent=1) if isinstance(sp.get(k), list) else sp.get(k))}</pre>"
                       for k in SECTIONS if sp.get(k))
        out.append(f"<h3>8. Specification{' (after one revision)' if rev else ''}</h3>{body}" + checks_html(s.get("specification_checks")))
    cr = s.get("critique") or {}
    if cr:
        out.append(f"<h3>9. Critic (overall: {e(cr.get('overall'))})</h3>" + table(cr.get("issues") or [], ["severity", "category", "target", "problem", "suggestion", "evidence"])
                   + f"<p class=muted>revision performed: {bool(rev)} (max one iteration)</p>")
    fin = s.get("final") or {}
    if fin:
        out.append(f"<h3>Final deterministic checks</h3><p>{e(fin['checks']['passed'])}/{e(fin['checks']['total'])} passed; failed: {e(fin['checks']['failed'] or 'none')}</p>")
    return "\n".join(out)


def saved_experiments_html() -> str:
    parts = ["<h2>Saved experiment results (not re-run)</h2><p class=muted>Read from saved files. Synthetic cases; deterministic metrics are proxies; "
             "any judge score is provisional (LLM judge, not expert-calibrated).</p>"]
    for path in sorted(EXPERIMENTS.glob("*/metrics_by_model.json")):
        if "INVALID" in path.parent.name:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("config") or {}
        parts.append(f"<h3>{e(path.parent.name)}</h3><p class=muted>{e(cfg.get('mode'))} · cases {e(cfg.get('cases'))} · reps {e(cfg.get('reps'))} · "
                     f"judge {e(cfg.get('judge_model'))} · prompt {e(cfg.get('prompt_version'))}</p>")
        rows = data.get("by_model") or []
        cols = ["model_id"] + [c for c in METRIC_COLS if any(c in r for r in rows)]
        parts.append(table(rows, cols))
    return "\n".join(parts)


def write_report(out: Path, results: list[dict], config: dict) -> Path:
    page = [f"<!DOCTYPE html><html lang=tr><head><meta charset=utf-8><title>ARIES end-to-end drafting run</title><style>{CSS}</style></head><body>",
            "<h1>ARIES — end-to-end patent drafting run (synthetic input)</h1>",
            f"<p class=muted>Production workflow outputs; no judge. Model {e(config['model']['model_id'])}, reasoning effort "
            f"{e(config['e2e_config']['reasoning_effort'])}, retrieval {e(config['e2e_config']['retrieval_method'])}. "
            "Selections marked auto/ai_recommendation are not human or expert reviewed.</p>"]
    page += [case_html(v) for v in results]
    page.append(saved_experiments_html())
    page.append("</body></html>")
    path = Path(out) / "report.html"
    path.write_text("\n".join(page), encoding="utf-8")
    return path
