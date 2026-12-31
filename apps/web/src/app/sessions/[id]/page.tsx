"use client";
import { useParams } from "next/navigation";
import React, { useCallback, useEffect, useState } from "react";
import { apiGet, apiPost } from "@/lib/api";
import { ErrorBox } from "@/components/ui";
import { WorkflowView } from "@/components/WorkflowView";

export default function SessionPage() {
  const { id } = useParams<{ id: string }>();
  const [view, setView] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [resumeErr, setResumeErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => apiGet(`/api/sessions/${id}`).then(setView).catch((e) => setErr(e.message)), [id]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (!view || !["running", "starting"].includes(view.status)) return;
    const t = setTimeout(load, 2000);
    return () => clearTimeout(t);
  }, [view, load]);
  const resume = async (decision: any) => {
    setBusy(true); setResumeErr(null);
    try { setView(await apiPost(`/api/sessions/${id}/resume`, { decision })); } catch (e: any) { setResumeErr(e.message); } finally { setBusy(false); }
  };
  if (err) return <ErrorBox error={err} />;
  if (!view) return <p className="muted">loading session…</p>;
  return <WorkflowView view={view} spansPath={`/api/sessions/${id}/spans`} onResume={resume} busy={busy || view.status === "running"} resumeError={resumeErr} />;
}
