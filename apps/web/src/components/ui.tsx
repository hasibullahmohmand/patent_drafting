"use client";
import React from "react";

export function Badge({ kind, children }: { kind?: "ok" | "warn" | "bad" | "accent" | "replay"; children: React.ReactNode }) {
  return <span className={`badge ${kind ?? ""}`}>{children}</span>;
}

const STATUS_KIND: Record<string, "ok" | "warn" | "bad" | "accent" | "replay" | undefined> = {
  done: "ok", completed: "ok", ok: "ok", passed: "ok", draft_for_review: "ok", finished: "ok",
  awaiting_review: "warn", running: "accent", starting: "accent", skipped: undefined, pending: undefined,
  not_in_saved_run: "replay", offline_recheck: "replay", needs_review_offline_recheck: "bad", passed_offline_recheck: "ok", failed: "bad", needs_review: "bad", error: "bad", truncated: "warn", rate_limited: "warn",
};

export function Status({ s }: { s?: string | null }) {
  if (!s) return null;
  return <Badge kind={STATUS_KIND[s]}>{s.replaceAll("_", " ")}</Badge>;
}

export function Table({ rows, cols, render }: { rows: any[]; cols: string[]; render?: Record<string, (r: any) => React.ReactNode> }) {
  if (!rows?.length) return <p className="muted">none</p>;
  return (
    <table>
      <thead>
        <tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i}>
            {cols.map((c) => (
              <td key={c}>{render?.[c] ? render[c](r) : fmt(r[c])}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function fmt(v: any): React.ReactNode {
  if (v === null || v === undefined) return <span className="muted">–</span>;
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  if (Array.isArray(v)) return v.map((x) => (typeof x === "object" ? JSON.stringify(x) : String(x))).join(", ");
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

export function Kpi({ v, l }: { v: React.ReactNode; l: string }) {
  return (
    <div className="kpi">
      <div className="v">{v}</div>
      <div className="l">{l}</div>
    </div>
  );
}

// Word-level diff (LCS) for revision comparison.
export function WordDiff({ before, after }: { before: string; after: string }) {
  const a = before.split(/(\s+)/), b = after.split(/(\s+)/);
  const n = a.length, m = b.length;
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const out: React.ReactNode[] = [];
  let i = 0, j = 0, k = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push(a[i]); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) { out.push(<span key={k++} className="del">{a[i]}</span>); i++; }
    else { out.push(<span key={k++} className="ins">{b[j]}</span>); j++; }
  }
  while (i < n) out.push(<span key={k++} className="del">{a[i++]}</span>);
  while (j < m) out.push(<span key={k++} className="ins">{b[j++]}</span>);
  return <div className="doc" style={{ fontFamily: "inherit", fontSize: 13 }}>{out}</div>;
}

export function Highlight({ text, words }: { text: string; words: string[] }) {
  if (!words?.length) return <>{text}</>;
  const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "giu");
  return <>{text.split(re).map((p, i) => (words.some((w) => w.toLocaleLowerCase("tr") === p.toLocaleLowerCase("tr")) ? <mark key={i} className="hl">{p}</mark> : p))}</>;
}

export function ErrorBox({ error }: { error?: string | null }) {
  if (!error) return null;
  return <div className="banner bad">{error}</div>;
}
