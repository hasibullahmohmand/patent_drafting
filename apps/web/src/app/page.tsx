"use client";

import { useCallback, useEffect, useState } from "react";
import { Sidebar } from "@/components/Sidebar";
import { MemoryView } from "@/features/sources/MemoryView";
import { MetricsView } from "@/features/sources/MetricsView";
import { NewProject } from "@/features/projects/NewProject";
import { ProjectView } from "@/features/projects/ProjectView";
import { api, message } from "@/lib/api";
import type { ProjectSummary, SystemStatus } from "@/lib/types";

const MEMORY = "hafiza";
const METRICS = "olcumler";

export default function Home() {
  const [view, setView] = useState(""); // project id, "hafiza" or empty for a new project
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [status, setStatus] = useState<SystemStatus>();
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [list, system] = await Promise.all([api.projects(), api.status()]);
      setProjects(list);
      setStatus(system);
      setError("");
    } catch (problem) {
      setError(message(problem));
    }
  }, []);

  // The address keeps the open project, so reloading the page does not lose it.
  useEffect(() => {
    const read = () => setView(decodeURIComponent(window.location.hash.slice(1)));
    read();
    void refresh();
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, [refresh]);

  const open = (next: string) => {
    window.location.hash = next;
    setView(next);
  };

  return (
    <div className="shell">
      <Sidebar projects={projects} status={status} active={view} onOpen={open} onMemory={() => open(MEMORY)} onMetrics={() => open(METRICS)} />
      <div className="content">
        {error && (
          <div className="banner" role="alert">
            {error} <button type="button" className="link" onClick={() => void refresh()}>Yeniden dene</button>
          </div>
        )}
        {view === MEMORY ? (
          <MemoryView />
        ) : view === METRICS ? (
          <MetricsView />
        ) : view ? (
          <ProjectView key={view} id={view} onChange={refresh} onDeleted={() => { open(""); void refresh(); }} />
        ) : (
          <NewProject onCreated={(id) => { open(id); void refresh(); }} />
        )}
      </div>
    </div>
  );
}
