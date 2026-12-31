"use client";
// Visual element inspector: original drawings with ONLY data-backed boxes.
// - OCR reference-number box (dashed): where local OCR read the numeral.
// - Model component box (solid): a component region returned by a grounding-capable model (state.visual.elements_visual).
// Human review decisions are stored separately (/api/sessions/{id}/visual-review) and never overwrite model predictions.
import React, { useEffect, useMemo, useRef, useState } from "react";
import { API_BASE, apiGet, apiPost, enc } from "../lib/api";
import { Badge, ErrorBox, Table } from "./ui";

type Box = { x1: number; y1: number; x2: number; y2: number; coordinate_system?: string };
type VisEl = {
  element_id: string; original_name?: string; original_reference_number?: string; source_document?: string; page_number?: number | null;
  image_id?: string | null; reference_box?: Box | null; component_box?: Box | null; component_box_source?: string | null;
  textual_evidence?: string; localization_status: string;
};

const arr = (b: any): Box | null => (Array.isArray(b) && b.length === 4 ? { x1: b[0], y1: b[1], x2: b[2], y2: b[3], coordinate_system: "image_pixels_top_left_origin" } : b && typeof b === "object" && "x1" in b ? b : null);
const imgId = (f: any) => (f?.document_id && f?.path ? `${f.document_id}/${f.path}` : f?.image_id ?? f?.figure_id ?? "");

/** Normalizes Agent 2's elements_visual, or falls back to the older detections (OCR reference boxes only; never a component box). */
function visualElements(st: any): { rows: VisEl[]; source: string } {
  const vis = st?.visual ?? {};
  if (Array.isArray(vis.elements_visual)) return { rows: vis.elements_visual, source: "elements_visual" };
  const figs: any[] = vis.figure_list ?? [];
  const rows: VisEl[] = (st?.extraction?.elements ?? []).map((e: any) => {
    const d = (vis.by_element?.[e.id] ?? [])[0] ?? (vis.detections ?? []).find((x: any) => x.label && String(x.label) === String(e.ref));
    const fig = d ? figs.find((f) => f.figure_id === d.figure_id && (!d.document_id || f.document_id === d.document_id)) : null;
    const ref = d && d.status === "ocr_confirmed" ? arr(d.validated_bbox) : null;
    return {
      element_id: e.id, original_name: e.name, original_reference_number: e.ref, source_document: fig?.document_id, page_number: d?.page ?? null,
      image_id: fig ? imgId(fig) : null, reference_box: ref, component_box: null, component_box_source: null, textual_evidence: e.evidence,
      localization_status: "not localized",
    };
  });
  return { rows, source: "detections_fallback" };
}

export function VisualInspector({ view }: { view: any }) {
  const st = view?.state ?? {};
  const figs: any[] = st.visual?.figure_list ?? [];
  const { rows, source } = useMemo(() => visualElements(st), [st]);
  const [fi, setFi] = useState(0);
  const [sel, setSel] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [reviewer, setReviewer] = useState("");
  const [note, setNote] = useState("");
  const [reassign, setReassign] = useState("");
  const [drawMode, setDrawMode] = useState(false);
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [decisions, setDecisions] = useState<any[]>([]);
  const [err, setErr] = useState<any>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const sid: string | undefined = view?.mode === "live" ? view?.session_id : undefined;

  useEffect(() => { if (sid) apiGet(`/api/sessions/${sid}/visual-review`).then((r) => setDecisions(r.decisions ?? [])).catch(() => setDecisions([])); }, [sid]);

  if (!figs.length) return <p className="muted">No drawing in this run's inputs; no visual localization to show.</p>;
  const fig = figs[Math.min(fi, figs.length - 1)];
  const iid = imgId(fig);
  const src = fig.document_id ? `${API_BASE}/api/documents/${fig.document_id}/image?path=${enc(fig.path)}` : null;
  const onFig = rows.filter((r) => r.image_id === iid || (!r.image_id?.includes("/") && r.image_id === fig.figure_id));
  const human = decisions.filter((d) => d.image_id === iid);
  const selRow = rows.find((r) => r.element_id === sel);

  const pt = (ev: React.MouseEvent) => {
    const svg = svgRef.current!; const r = svg.getBoundingClientRect();
    return { x: ((ev.clientX - r.left) / r.width) * fig.width, y: ((ev.clientY - r.top) / r.height) * fig.height };
  };
  const save = async (action: string, extra: any = {}) => {
    if (!sid || !sel || !reviewer.trim()) return;
    setErr(null);
    try {
      await apiPost(`/api/sessions/${sid}/visual-review`, { element_id: sel, image_id: iid, action, reviewer: reviewer.trim(), note, ...extra });
      setDecisions((await apiGet(`/api/sessions/${sid}/visual-review`)).decisions ?? []);
      setNote("");
    } catch (e: any) { setErr(e.message ?? String(e)); }
  };
  const statusKind = (s: string) => (s === "localized" ? "ok" : s === "requires review" ? "warn" : undefined);

  return (
    <div className="vi">
      <div className="row">
        {figs.map((f, i) => <button key={imgId(f) + i} className={i === fi ? "on" : ""} onClick={() => { setFi(i); setDrag(null); }}>{f.figure_id} <span className="muted">p.{f.page ?? "–"}</span></button>)}
        <span className="muted">zoom</span>
        <button onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}>−</button>
        <button onClick={() => setZoom(1)}>fit</button>
        <button onClick={() => setZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))}>+</button>
        <span className="muted">{Math.round(zoom * 100)}%</span>
        <span className="legend"><span className="lg ref" /> OCR reference-number box <span className="lg comp" /> model component box <span className="lg hum" /> human-drawn box</span>
      </div>
      {source === "detections_fallback" && <p className="muted">This run has no component localization (no grounding-capable model ran). Only OCR-confirmed reference-number boxes are shown; components are "not localized".</p>}
      <div className="vi-grid">
        <div className="vi-canvas">
          <div className="overlay" style={{ width: `${zoom * 100}%` }}>
            {src && <img src={src} alt={fig.figure_id} />}
            <svg ref={svgRef} viewBox={`0 0 ${fig.width} ${fig.height}`} preserveAspectRatio="none" className={drawMode ? "drawing" : ""}
              onMouseDown={(e) => { if (!drawMode) return; const p = pt(e); setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y }); }}
              onMouseMove={(e) => { if (!drawMode || !drag) return; const p = pt(e); setDrag({ ...drag, x1: p.x, y1: p.y }); }}>
              {onFig.map((r) => {
                const on = r.element_id === sel;
                return (
                  <g key={r.element_id} onClick={() => !drawMode && setSel(r.element_id)} className={on ? "vi-on" : ""}>
                    {r.component_box && <><rect className="vbox comp" x={r.component_box.x1} y={r.component_box.y1} width={r.component_box.x2 - r.component_box.x1} height={r.component_box.y2 - r.component_box.y1} />
                      <text className="vlabel" x={r.component_box.x1 + 3} y={r.component_box.y1 + 14}>{r.element_id} {r.original_name}{r.component_box_source ? ` · ${r.component_box_source}` : ""}</text></>}
                    {r.reference_box && <><rect className="vbox ref" x={r.reference_box.x1 - 3} y={r.reference_box.y1 - 3} width={r.reference_box.x2 - r.reference_box.x1 + 6} height={r.reference_box.y2 - r.reference_box.y1 + 6} />
                      <text className="vlabel" x={r.reference_box.x2 + 6} y={r.reference_box.y1 + 12}>{r.original_reference_number}</text></>}
                  </g>
                );
              })}
              {human.filter((d) => d.box).map((d, i) => <rect key={i} className="vbox hum" x={d.box.x1} y={d.box.y1} width={d.box.x2 - d.box.x1} height={d.box.y2 - d.box.y1} />)}
              {drag && <rect className="vbox hum" x={Math.min(drag.x0, drag.x1)} y={Math.min(drag.y0, drag.y1)} width={Math.abs(drag.x1 - drag.x0)} height={Math.abs(drag.y1 - drag.y0)} />}
            </svg>
          </div>
          <div className="muted">{fig.caption} · {fig.width}×{fig.height} px · coordinates: image pixels, origin top-left</div>
        </div>
        <div className="vi-side">
          <h4>Elements (model predictions)</h4>
          <Table rows={rows} cols={["element_id", "original_name", "original_reference_number", "page_number", "localization_status", "boxes"]} render={{
            element_id: (r: VisEl) => <a href="#" onClick={(e) => { e.preventDefault(); setSel(r.element_id); const k = figs.findIndex((f) => imgId(f) === r.image_id); if (k >= 0) setFi(k); }} className={r.element_id === sel ? "vi-sel" : ""}>{r.element_id}</a>,
            localization_status: (r: VisEl) => <Badge kind={statusKind(r.localization_status)}>{r.localization_status}</Badge>,
            boxes: (r: VisEl) => <span className="muted">{r.reference_box ? "ref ✓" : "ref –"} · {r.component_box ? `component ✓${r.component_box_source ? ` (${r.component_box_source})` : ""}` : "component –"}</span>,
          }} />
          {selRow && <div className="card">
            <b>{selRow.element_id} · {selRow.original_name}</b> <span className="muted">ref {selRow.original_reference_number ?? "–"} · {selRow.source_document ?? "–"} p.{selRow.page_number ?? "–"}</span>
            <div className="muted">«{selRow.textual_evidence}»</div>
            <h4>Human review</h4>
            {!sid ? <p className="muted">Review is available for live sessions only (saved replays are read-only).</p> : <>
              <div className="row"><input type="text" placeholder="reviewer name" value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
                <input type="text" placeholder="note (optional)" value={note} onChange={(e) => setNote(e.target.value)} /></div>
              <div className="row">
                <button disabled={!reviewer.trim()} onClick={() => save("confirm")}>confirm association</button>
                <button disabled={!reviewer.trim()} onClick={() => save("reject")}>reject</button>
                <select value={reassign} onChange={(e) => setReassign(e.target.value)}><option value="">reassign to…</option>{rows.filter((r) => r.element_id !== sel).map((r) => <option key={r.element_id} value={r.element_id}>{r.element_id} {r.original_name}</option>)}</select>
                <button disabled={!reviewer.trim() || !reassign} onClick={() => save("reassign", { reassign_to: reassign })}>reassign</button>
                <button className={drawMode ? "on" : ""} onClick={() => { setDrawMode(!drawMode); setDrag(null); }}>{drawMode ? "cancel drawing" : "draw box"}</button>
                {drag && <button disabled={!reviewer.trim() || Math.abs(drag.x1 - drag.x0) < 3 || Math.abs(drag.y1 - drag.y0) < 3}
                  onClick={async () => { await save("draw", { box: { x1: Math.round(Math.min(drag.x0, drag.x1)), y1: Math.round(Math.min(drag.y0, drag.y1)), x2: Math.round(Math.max(drag.x0, drag.x1)), y2: Math.round(Math.max(drag.y0, drag.y1)) } }); setDrag(null); setDrawMode(false); }}>save drawn box</button>}
              </div>
              {err && <ErrorBox error={err} />}
            </>}
          </div>}
          <h4>Recorded human decisions <span className="muted">(separate from model predictions)</span></h4>
          {decisions.length === 0 ? <p className="muted">None recorded.</p> :
            <Table rows={decisions} cols={["timestamp", "reviewer", "element_id", "action", "reassign_to", "box", "note"]} render={{ box: (d: any) => d.box ? `${d.box.x1},${d.box.y1},${d.box.x2},${d.box.y2}` : "–" }} />}
        </div>
      </div>
    </div>
  );
}
