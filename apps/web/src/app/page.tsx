"use client";

import { useCallback, useEffect, useState } from "react";
import { sampleFiles, SAMPLE_TITLE } from "@/features/tests/sample";
import { TestsPage } from "@/features/tests/TestsPage";
import { errorText } from "@/features/projects/labels";
import { HomeView } from "@/features/shell/HomeView";
import { isTestProject, Shell, type View } from "@/features/shell/Shell";
import { NewInvention } from "@/features/projects/NewInvention";
import { ProjectWorkspace } from "@/features/projects/ProjectWorkspace";
import { Notice } from "@/features/projects/WorkspacePanels";
import {
  createProject,
  getRuntime,
  listProjects,
  uploadSource,
  type ProjectSummary,
  type Runtime,
} from "@/lib/api";

const LAST_PROJECT = "aries.project";

function suggestKey(existing: ProjectSummary[]): string {
  const year = new Date().getFullYear();
  for (let n = 1; ; n += 1) {
    const key = `BLS-${year}-${String(n).padStart(3, "0")}`;
    if (!existing.some((p) => p.project_key === key)) return key;
  }
}

export default function HomePage() {
  const [projects, setProjects] = useState<ProjectSummary[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [startAt, setStartAt] = useState<string>();
  const [problem, setProblem] = useState<string>();
  const [view, setView] = useState<View>("home");
  const [busy, setBusy] = useState(false);
  const [runtime, setRuntime] = useState<Runtime | null>(null);
  const [error, setError] = useState<string | null>(null);

  const open = (key: string, node?: string) => {
    setSelected(key);
    setStartAt(node);
    setProblem(undefined);
    try {
      localStorage.setItem(LAST_PROJECT, key);
    } catch {
      // The choice is only a convenience.
    }
  };

  const refresh = useCallback(async (preferred?: string) => {
    setError(null);
    try {
      const items = await listProjects();
      setProjects(items);
      let last: string | null = preferred ?? null;
      try {
        last ??= localStorage.getItem(LAST_PROJECT);
      } catch {
        // Storage can be unavailable.
      }
      setSelected(
        (
          items.find((p) => p.project_key === preferred) ??
          items.find((p) => p.project_key === last && !isTestProject(p.project_key)) ??
          items.find((p) => !isTestProject(p.project_key))
        )?.project_key ?? null,
      );
    } catch (e) {
      setError(errorText(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
    getRuntime()
      .then(setRuntime)
      .catch(() => undefined);
  }, [refresh]);

  const project = projects?.find((p) => p.project_key === selected);

  async function openSample() {
    setBusy(true);
    setError(null);
    try {
      const key = suggestKey(projects ?? []);
      await createProject({
        project_key: key,
        title: SAMPLE_TITLE,
        technical_field: "akışkan kontrolü",
        data_classification: "public",
      });
      for (const { role, file } of await sampleFiles())
        await uploadSource(key, file, undefined, role);
      await refresh(key);
      open(key);
      setView("overview");
    } catch (e) {
      setError(errorText(e));
    }
    setBusy(false);
  }

  const shell = {
    view,
    onView: setView,
    projects: projects ?? [],
    selected,
    onSelect: (key: string) => {
      open(key);
      setView("overview");
    },
    runtime,
  };
  if (project && ["overview", "flow", "log"].includes(view))
    return (
      <ProjectWorkspace
        key={`${project.project_key}:${startAt ?? ""}`}
        project={project}
        shell={shell}
        startAt={startAt}
        problem={problem}
      />
    );
  return (
    <Shell {...shell}>
      {error && (
        <div className="page">
          <Notice tone="bad">
            {error}{" "}
            <button type="button" className="link" onClick={() => void refresh()}>
              Yeniden dene
            </button>
          </Notice>
        </div>
      )}
      {view === "tests" ? (
        <TestsPage
          runtime={runtime}
          onOpenStep={(key, node) => {
            void refresh(key).then(() => {
              open(key, node);
              setView("flow");
            });
          }}
        />
      ) : projects === null ? (
        !error && <p className="page empty">Buluşlar yükleniyor…</p>
      ) : view === "new" ? (
        <NewInvention
          projectKey={suggestKey(projects)}
          runtime={runtime}
          onReady={(key, node, trouble) => {
            void refresh(key).then(() => {
              open(key, node);
              setProblem(trouble);
              setView("flow");
            });
          }}
        />
      ) : (
        <HomeView
          projects={projects}
          runtime={runtime}
          busy={busy}
          onView={setView}
          onOpen={shell.onSelect}
          onSample={() => void openSample()}
        />
      )}
    </Shell>
  );
}
