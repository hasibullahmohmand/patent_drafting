"use client";
// Read-only panels for each workflow step (saved replay and live sessions use the same panels).
import React from "react";
import { Badge, Highlight, Status, Table, WordDiff, fmt } from "./ui";

const SECTION_TITLES: Record<string, string> = {
  teknik_alan: "Teknik Alan", teknigin_bilinen_durumu: "Tekniğin Bilinen Durumu", bulusun_amaci: "Buluşun Amacı",
  kisa_aciklama: "Buluşun Kısa Açıklaması", sekillerin_aciklamasi: "Şekillerin Açıklaması", referans_numaralari: "Referans Numaraları",
  detayli_aciklama: "Buluşun Detaylı Açıklaması", sanayiye_uygulanabilirlik: "Sanayiye Uygulanabilirlik",
};
const AGENTS: Record<string, string[]> = {
  element_extraction: ["element_extraction"], element_naming: ["element_naming"], definition_alternatives: ["definition_alternatives"],
  claims_generation: ["claims_generation"], specification_generation: ["specification_generation"], critic: ["critic"],
  revision: ["claims_revision", "specification_revision"],
};

function reviewerBadge(r?: string | null) {
  if (!r) return <Badge>no review recorded</Badge>;
  if (r.includes("not_human") || r.includes("not_expert")) return <Badge kind="warn">{r}</Badge>;
  if (r.startsWith("oracle")) return <Badge kind="replay">{r}</Badge>;
  return <Badge kind="ok">human: {r}</Badge>;
}

export function Calls({ state, node }: { state: any; node: string }) {
  const names = AGENTS[node];
  if (!names) return null;
  const calls = (state.calls ?? []).filter((c: any) => names.includes(c.agent));
  if (!calls.length) return null;
  return (
    <details style={{ marginTop: 10 }}>
      <summary className="muted">Model calls ({calls.length}) — prompt version, budget, tokens, cache</summary>
      <Table rows={calls.flatMap((c: any) => (c.attempts ?? []).map((a: any) => ({ agent: c.agent, prompt: c.prompt_version, reasoning: c.reasoning_effort, ...a })))}
        cols={["agent", "prompt", "reasoning", "attempt", "max_tokens", "status", "cache_hit", "finish_reason", "input_tokens", "output_tokens", "reasoning_tokens", "latency_s"]} />
      {calls.map((c: any, i: number) => (
        <details key={i}><summary className="muted">raw output: {c.agent}</summary><pre>{c.raw_output}</pre></details>
      ))}
    </details>
  );
}

function Checks({ checks }: { checks?: any[] }) {
  if (!checks?.length) return null;
  return (
    <div className="row" style={{ marginTop: 8 }}>
      {checks.map((c) => (
        <span key={c.name} title={JSON.stringify(c.details)}><Badge kind={c.passed ? "ok" : "bad"}>{c.passed ? "✓" : "✗"} {c.name}</Badge></span>
      ))}
    </div>
  );
}

function ClaimsList({ claims, flagged }: { claims: any[]; flagged?: Record<number, string[]> }) {
  return (
    <div className="doc">
      {claims.map((c) => (
        <p key={c.no} style={{ margin: "0 0 10px" }}>
          <b>{c.no}.</b> <Highlight text={c.text} words={flagged?.[c.no] ?? []} />{" "}
          <span className="muted">({c.type}{c.depends_on ? `, depends on ${c.depends_on}` : ""})</span>
        </p>
      ))}
    </div>
  );
}

export function StepPanel({ node, state, view }: { node: string; state: any; view: any }) {
  const s = state;
  switch (node) {
    case "invention_analysis": {
      const a = s.analysis ?? {};
      return (
        <div>
          <p>Input role <Badge>{s.input_document?.role}</Badge> · classification <Badge>{s.data_classification}</Badge> · family excluded from retrieval <Badge>{s.family_key ?? "none"}</Badge>
            {s.input_document?.rejected_roles?.length > 0 && <> · rejected roles: {s.input_document.rejected_roles.join(", ")}</>}</p>
          <div className="grid2">
            <div><h3>Input document</h3><div className="doc">{s.input_document?.text}</div></div>
            <div>
              <h3>Sections</h3><p>{(a.sections ?? []).map((x: string, i: number) => <Badge key={i}>{x || "(header)"}</Badge>)}</p>
              <h3>Prior-art text (kept out of the invention)</h3><pre>{a.prior_art_text || "–"}</pre>
              <h3>Invention text (support source for claims and gates)</h3><pre>{a.invention_text ?? "(not recorded in this saved run)"}</pre>
              <h3>Advantages</h3><pre>{a.advantages_text || "–"}</pre>
            </div>
          </div>
        </div>
      );
    }
    case "element_extraction": {
      const ex = s.extraction ?? {};
      return (
        <div>
          <p>{ex.summary}</p>
          <h3>1 · Extracted elements (current invention)</h3>
          <Table rows={ex.elements ?? []} cols={["id", "kind", "name", "ref", "term", "evidence"]} />
          <h3>Technical features</h3><Table rows={ex.technical_features ?? []} cols={["id", "text", "elements"]} />
          <h3>Relationships</h3><Table rows={ex.relationships ?? []} cols={["source", "relation", "target"]} />
          <h3>Excluded prior-art components</h3><p>{(ex.excluded_prior_art ?? []).map((p: string) => <Badge key={p}>{p}</Badge>)}</p>
          <p className="muted">Structural issues: {(s.extraction_issues ?? []).join("; ") || "none"}</p>
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "contextual_rag": {
      const r = s.retrieval ?? {};
      const els = Object.fromEntries((s.extraction?.elements ?? []).map((e: any) => [e.id, e]));
      return (
        <div>
          <p>2 · Retrieved historical elements and definitions — method <Badge kind="accent">{r.method}</Badge>, k={r.k}, own family <Badge>{r.family_excluded}</Badge> excluded before retrieval.
            Used for terminology and general knowledge only.</p>
          {Object.entries(r.by_element ?? {}).map(([eid, hits]: any) => (
            <div key={eid} className="card" style={{ marginBottom: 8 }}>
              <b>{eid}</b> {els[eid]?.name}
              <Table rows={hits} cols={["rank", "definition_id", "element_name", "score", "family_key", "specificity_markers", "text"]} />
            </div>
          ))}
        </div>
      );
    }
    case "element_naming": {
      const n = s.naming;
      if (!n) return <p className="muted">This step was added after this run was recorded; the saved run approved the extraction terms directly.</p>;
      return (
        <div>
          <h3>3 · Suggested alternative names (max 3 per element, with provenance)</h3>
          {Object.entries(n.names ?? {}).map(([eid, x]: any) => (
            <div key={eid} className="card" style={{ marginBottom: 8 }}>
              <b>{eid}</b> source name <b>{x.original_name}</b> {x.ref && <Badge>ref {x.ref}</Badge>} <span className="muted">extraction term: {x.extraction_term}</span>
              <ul>
                {x.alternatives.map((a: any) => (
                  <li key={a.name}>{a.name} <Badge kind={a.basis === "historical" ? "accent" : undefined}>{a.basis}</Badge>{" "}
                    {a.sources.length > 0 && <span className="muted">from {a.source_terms.join(", ")} [{a.sources.join(", ")}]</span>} <span className="muted">{a.reason}</span></li>
                ))}
              </ul>
            </div>
          ))}
          <h3>4 · Additional element suggestions <Badge kind="warn">require evidence · never inserted automatically</Badge></h3>
          <Table rows={n.additional_suggestions ?? []} cols={["name", "reason", "evidence", "evidence_verbatim", "status"]} />
          <p className="muted">Naming issues: {(s.naming_issues ?? []).join("; ") || "none"}</p>
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "element_approval": {
      const rv = s.element_review ?? {};
      return (
        <div>
          <p>Policy <Badge>{rv.policy}</Badge> · reviewer {reviewerBadge(rv.reviewer)} · rejected: {(rv.rejected ?? []).join(", ") || "none"}</p>
          <h3>5 · Approved element names</h3>
          <Table rows={s.approved_elements ?? []} cols={["id", "original_name", "name", "ref", "term", "name_source", "retrieval_provenance"]}
            render={{ original_name: (r) => r.original_name ?? r.name, term: (r) => <b>{r.term}</b> }} />
        </div>
      );
    }
    case "definition_alternatives":
      return (
        <div>
          <h3>6 · Alternative definitions (approved elements only; general and case-specific knowledge kept apart)</h3>
          {(s.definitions?.definitions ?? []).map((d: any) => (
            <div className="card" key={d.element_id} style={{ marginBottom: 10 }}>
              <b>{d.element_id}</b>
              <div className="grid2">
                <div><div className="muted">General knowledge (retrieved, with sources)</div>
                  <ul>{(d.general_knowledge ?? []).map((g: any, i: number) => <li key={i}>{g.fact} <span className="muted">[{(g.sources ?? []).join(", ")}]</span></li>)}</ul></div>
                <div><div className="muted">Case-specific knowledge (verbatim evidence)</div>
                  <ul>{(d.case_facts ?? []).map((c: any, i: number) => <li key={i}>{c.fact} <span className="muted">«{c.evidence}»</span></li>)}</ul></div>
              </div>
              {(d.alternatives ?? []).map((a: any) => (
                <div key={a.id} className={`alt ${a.id === d.recommended ? "rec" : ""}`}><b>{a.id}</b> <Badge>{a.style}</Badge> {a.id === d.recommended && <Badge kind="accent">AI recommended</Badge>} {a.text}</div>
              ))}
              <div className="muted">AI reason: {d.reason}</div>
            </div>
          ))}
          <p className="muted">Structural issues: {(s.definition_issues ?? []).join("; ") || "none"}</p>
          <Calls state={s} node={node} />
        </div>
      );
    case "definition_selection": {
      const ds = s.definition_selection ?? {};
      return (
        <div>
          <p>Policy <Badge>{ds.policy}</Badge> · reviewer {reviewerBadge(ds.reviewer)}</p>
          <Table rows={s.selected_definitions ?? []} cols={["id", "term", "ref", "definition_id", "style", "edited", "definition"]} />
        </div>
      );
    }
    case "definition_grounding_gate": {
      const g = s.definition_grounding;
      const rc = view?.grounding_recheck;
      if (!g && rc) return (
        <div>
          <div className="banner replay">{rc.label}</div>
          <Table rows={rc.definitions} cols={["element_id", "term", "definition_id", "text", "historical_only", "ungrounded", "passed"]}
            render={{ text: (r) => <Highlight text={r.text} words={r.historical_only} />, passed: (r) => <Status s={r.passed ? "passed" : "failed"} /> }} />
          <p className="muted">With the gate active, failing AI-selected definitions are replaced by the most grounded alternative, or sent to the human reviewer.</p>
        </div>
      );
      if (!g) return <p className="muted">Gate added after this run was recorded.</p>;
      return (
        <div>
          <p>{g.passed ? <Badge kind="ok">passed</Badge> : <Badge kind="bad">unresolved: {g.unresolved.join(", ")}</Badge>} · decided by {reviewerBadge(g.reviewer)}</p>
          <Table rows={g.before} cols={["element_id", "term", "definition_id", "text", "historical_only", "ungrounded", "passed"]}
            render={{ text: (r) => <Highlight text={r.text} words={r.historical_only} />, passed: (r) => <Status s={r.passed ? "passed" : "failed"} /> }} />
          <h3>Actions</h3><pre>{JSON.stringify(g.actions, null, 1)}</pre>
        </div>
      );
    }
    case "claims_generation": {
      const rows = s.claims_grounding?.before_revision?.rows ?? s.claims_grounding?.rows ?? view?.grounding_recheck?.claims_first_draft ?? [];
      const flagged = Object.fromEntries(rows.map((r: any) => [r.claim, r.historical_only]));
      const claims = s.revision?.claims_before ?? s.claims ?? [];
      return (
        <div>
          <p className="muted">{s.revision ? "First draft (before the critic revision; final claims are in the Final draft step)." : "Claims."} Highlighted words: historical-only content flagged by the grounding gate.</p>
          <ClaimsList claims={claims} flagged={flagged} />
          {!s.revision && <Checks checks={s.claims_checks} />}
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "claims_grounding_gate": {
      const g = s.claims_grounding;
      const rc = view?.grounding_recheck;
      if (!g && rc) return (
        <div>
          <div className="banner replay">{rc.label}</div>
          <h3>First draft</h3><Table rows={rc.claims_first_draft} cols={["claim", "historical_only", "ungrounded", "passed"]} render={{ passed: (r) => <Status s={r.passed ? "passed" : "failed"} /> }} />
          <h3>Final (recorded)</h3><Table rows={rc.claims_final} cols={["claim", "historical_only", "ungrounded", "passed"]} render={{ passed: (r) => <Status s={r.passed ? "passed" : "failed"} /> }} />
        </div>
      );
      if (!g) return <p className="muted">Gate added after this run was recorded.</p>;
      const sections = [g.before_revision && { title: "After claims generation", d: g.before_revision }, { title: g.stage === "after_revision" ? "After revision" : "After claims generation", d: g }].filter(Boolean) as any[];
      return (
        <div>
          {sections.map((x) => (
            <div key={x.title}><h3>{x.title} {x.d.passed ? <Badge kind="ok">passed</Badge> : <Badge kind="bad">historical-only content</Badge>}</h3>
              <Table rows={x.d.rows} cols={["claim", "historical_only", "ungrounded", "passed"]} /></div>
          ))}
        </div>
      );
    }
    case "specification_generation": {
      const sp = s.revision?.specification_before ?? s.specification ?? {};
      return (
        <div>
          {s.revision && <p className="muted">Specification before revision (final text in the Final draft step).</p>}
          {Object.keys(SECTION_TITLES).filter((k) => sp[k] && (!Array.isArray(sp[k]) || sp[k].length)).map((k) => (
            <div key={k}><h3>{SECTION_TITLES[k]}</h3>
              {k === "referans_numaralari" ? <Table rows={sp[k]} cols={["ref", "term"]} /> : Array.isArray(sp[k]) ? <ul>{sp[k].map((x: string, i: number) => <li key={i}>{x}</li>)}</ul> : <div className="doc">{sp[k]}</div>}
            </div>
          ))}
          {!s.revision && <Checks checks={s.specification_checks} />}
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "critic": {
      const c = s.critique ?? {};
      return (
        <div>
          <p>Overall <Status s={c.overall === "pass" ? "passed" : "needs_review"} /> ({c.overall})</p>
          <Table rows={c.issues ?? []} cols={["severity", "category", "target", "problem", "suggestion", "evidence"]}
            render={{ severity: (r) => <Badge kind={r.severity === "high" ? "bad" : r.severity === "medium" ? "warn" : undefined}>{r.severity}</Badge> }} />
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "revision": {
      const r = s.revision;
      if (!r) return <p className="muted">No revision: the critic passed and the claims gate did not fail.</p>;
      const before = (r.claims_before ?? []).map((c: any) => `${c.no}. ${c.text}`).join("\n\n");
      const after = (s.claims ?? []).map((c: any) => `${c.no}. ${c.text}`).join("\n\n");
      return (
        <div>
          <p>Iteration {r.iteration} (maximum one). Claim issues: {r.claim_issues.length}, specification issues: {r.spec_issues.length}.</p>
          <h3>Claims: before → after</h3><WordDiff before={before} after={after} />
          <h3>Detailed description: before → after</h3>
          <WordDiff before={r.specification_before?.detayli_aciklama ?? ""} after={s.specification?.detayli_aciklama ?? ""} />
          <h3>Issues sent to revision</h3><Table rows={[...r.claim_issues, ...r.spec_issues]} cols={["severity", "category", "target", "problem", "suggestion"]} />
          <Calls state={s} node={node} />
        </div>
      );
    }
    case "finalize": {
      const f = s.final ?? {};
      return (
        <div>
          <p>Status <Status s={f.status ?? "status_not_recorded"} /> · deterministic checks {f.checks?.passed}/{f.checks?.total}
            {f.checks?.failed?.length ? <> · failed: {f.checks.failed.join(", ")}</> : null} · revised: {fmt(f.revised)}</p>
          {view?.rechecks && <p className="muted">Offline re-check with tightened checks: {view.rechecks.passed}/{view.rechecks.total}; failed: {view.rechecks.failed.join(", ") || "none"}</p>}
          <Checks checks={[...(s.claims_checks ?? []), ...(s.specification_checks ?? [])]} />
          <h3>Final claims</h3><ClaimsList claims={s.claims ?? []} />
          <h3>Full draft text</h3><div className="doc">{f.document_text}</div>
        </div>
      );
    }
  }
  return null;
}
