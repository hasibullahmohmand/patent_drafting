"use client";
import { useParams } from "next/navigation";
import React, { useEffect, useState } from "react";
import { apiGet, enc } from "@/lib/api";
import { ErrorBox } from "@/components/ui";
import { WorkflowView } from "@/components/WorkflowView";

export default function ReplayPage() {
  const p = useParams<{ runId: string; caseId: string }>();
  const caseId = decodeURIComponent(p.caseId);
  const [view, setView] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    apiGet(`/api/runs/${p.runId}/cases/${enc(caseId)}`).then(setView).catch((e) => setErr(e.message));
  }, [p.runId, caseId]);
  if (err) return <ErrorBox error={err} />;
  if (!view) return <p className="muted">loading saved run…</p>;
  return <WorkflowView view={view} spansPath={`/api/runs/${p.runId}/cases/${enc(caseId)}/spans`} />;
}
