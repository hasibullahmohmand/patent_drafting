"use client";

import { useEffect, useState } from "react";
import { api, message } from "@/lib/api";
import type { Metrics } from "@/lib/types";

const NAMES: Record<string, string> = {
  "model:parts": "Unsur çıkarma ve tanım yazma",
  "model:definitions": "İstem planı",
  "model:plan": "İstemleri kurma",
  "model:claims": "Tarifname yazma",
  "expert:parts": "Uzman: unsurları onaylama",
  "expert:definitions": "Uzman: tanımları seçme",
  "expert:plan": "Uzman: istem planı",
  "expert:claims": "Uzman: istemleri düzeltme",
  error: "Yarıda kalan işlem",
};

const duration = (seconds: number) =>
  seconds < 90 ? `${Math.round(seconds)} sn` : `${(seconds / 60).toLocaleString("tr-TR", { maximumFractionDigits: 1 })} dk`;

export function MetricsView() {
  const [metrics, setMetrics] = useState<Metrics>();
  const [error, setError] = useState("");
  useEffect(() => { api.metrics().then(setMetrics, (problem) => setError(message(problem))); }, []);
  const total = metrics?.approved_definitions ?? 0;

  return (
    <main className="work">
      <h1>Ölçümler</h1>
      <p className="lead-left">Bu bilgisayardaki bütün projelerden. Buluş metni içermez.</p>
      {error && <p className="problem" role="alert">{error}</p>}
      {metrics && (
        <>
          <div className="numbers">
            <div className="card"><strong>{total ? `%${Math.round((100 * metrics.accepted_unchanged) / total)}` : "—"}</strong><span>öneri değiştirilmeden kabul edildi</span></div>
            <div className="card"><strong>{metrics.accepted_unchanged} / {total}</strong><span>aynen kabul edilen / onaylanan tanım sürümü</span></div>
          </div>
          {metrics.durations.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Adım</th><th>Kaç kez</th><th>Ortalama süre</th></tr></thead>
                <tbody>{metrics.durations.map((row) => <tr key={row.name}><td>{NAMES[row.name] ?? row.name}</td><td>{row.times}</td><td>{duration(row.average_seconds)}</td></tr>)}</tbody>
              </table>
            </div>
          )}
          <p className="small muted">Uzman süresi, ekranın açık kaldığı süredir; ara verilen zaman da içindedir.</p>
        </>
      )}
    </main>
  );
}
