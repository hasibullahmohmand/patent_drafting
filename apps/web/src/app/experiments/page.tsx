"use client";
import React, { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";
import { Badge, ErrorBox, Status, Table, fmt } from "@/components/ui";

const MODEL_COLS = ["model_id", "runs", "status_success", "status_quality_failure", "status_rate_limited", "element_f1", "hallucination_count",
  "evidence_verbatim_rate", "feature_correctness_proxy", "relationship_validity", "definition_faithfulness_proxy", "latency_s_mean", "output_tokens_mean",
  "judge_overall_mean"];

export default function ExperimentsPage() {
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { apiGet("/api/experiments").then(setD).catch((e) => setErr(e.message)); }, []);
  if (err) return <ErrorBox error={err} />;
  if (!d) return <p className="muted">loading…</p>;
  const tok = d.token_optimisation;
  return (
    <div>
      <h1>Experiments & evaluation</h1>
      <div className="banner replay">{d.note}</div>

      <div className="panel">
        <h2 style={{ marginTop: 0 }}>Token optimisation (measured, saved runs)</h2>
        <p className="muted">{tok.note}</p>
        <Table rows={tok.runs} cols={["run", "case_id", "prompts", "reasoning", "calls", "attempts", "budget_retries", "output_tokens", "reasoning_tokens", "model_latency_s", "wall_seconds", "cost_usd"]}
          render={{
            prompts: (r) => r.prompts.filter((p: string) => p?.startsWith("claims")).join(", "),
            reasoning: (r) => <span>{r.reasoning_default}{Object.keys(r.reasoning_by_agent ?? {}).length ? `; ${Object.entries(r.reasoning_by_agent).map(([a, v]) => `${a}=${v}`).join(", ")}` : ""}</span>,
            calls: (r) => r.totals.calls, attempts: (r) => r.totals.attempts, budget_retries: (r) => r.totals.budget_retries,
            output_tokens: (r) => r.totals.output_tokens.toLocaleString(), reasoning_tokens: (r) => r.totals.reasoning_tokens.toLocaleString(),
            model_latency_s: (r) => r.totals.model_latency_s, cost_usd: (r) => `$${r.totals.cost_usd}`,
          }} />
        <h3>Per-agent attempts</h3>
        {tok.runs.map((r: any) => (
          <details key={r.run + r.case_id}><summary>{r.run} · {r.case_id}</summary>
            <Table rows={r.per_agent.flatMap((c: any) => c.attempts.map((a: any) => ({ agent: c.agent, prompt: c.prompt_version, reasoning: c.reasoning_effort, ...a })))}
              cols={["agent", "prompt", "reasoning", "max_tokens", "status", "output_tokens", "reasoning_tokens", "latency_s", "cache_hit"]} />
          </details>
        ))}
        <h3>Reasoning probe (element extraction, synthetic:P9101)</h3>
        <Table rows={tok.reasoning_probe} cols={["effort", "status", "latency_s", "usage", "reasoning_tokens", "finish_reason"]} />
        <p className="muted">Reference: the same extraction at effort=low used 2,653 output tokens (2,091 reasoning), 14.9 s. Single sample.</p>
      </div>

      <div className="panel">
        <h2 style={{ marginTop: 0 }}>Model comparison (invention analysis, synthetic cases)</h2>
        {d.model_comparisons.filter((m: any) => !m.invalid).map((m: any) => (
          <div key={m.run} style={{ marginBottom: 16 }}>
            <h3>{m.run} <Status s={m.status} /> <Badge kind="warn">{m.judge_label}</Badge></h3>
            <p className="muted">mode {m.config?.mode} · cases {fmt(m.config?.cases)} · reps {m.config?.reps} · judge {m.config?.judge_model ?? "none"} · prompt {m.config?.prompt_version}</p>
            {m.status === "finished" ? <Table rows={m.by_model} cols={MODEL_COLS.filter((c) => c === "model_id" || m.by_model.some((r: any) => c in r))} />
              : <p>Running or incomplete: {m.completed_responses} responses saved so far. Not interrupted; metrics appear when it finishes.</p>}
          </div>
        ))}
        <p className="muted">Excluded: {d.model_comparisons.filter((m: any) => m.invalid).map((m: any) => m.run).join(", ")} (runner bug, kept for audit).</p>
      </div>

      <div className="panel">
        <h2 style={{ marginTop: 0 }}>Judge candidate validation</h2>
        {d.judge_validation.map((j: any) => (
          <div key={j.run}><h3>{j.run} <Status s={j.status} /> <Badge kind="warn">{j.label}</Badge></h3>
            {j.summary ? <pre>{JSON.stringify(j.summary, null, 1)}</pre> : <Table rows={j.results} cols={["source_model", "variant", "rep", "status", "mean_valid_score", "error"]} />}
          </div>
        ))}
      </div>
    </div>
  );
}
