"use client";

import { useState, type ReactNode } from "react";
import type { ProjectSummary, Runtime } from "@/lib/api";
import { Icon, type IconName } from "./Icon";

export type View = "home" | "overview" | "flow" | "log" | "tests" | "new";

export interface ShellProps {
  view: View;
  onView: (view: View) => void;
  projects: ProjectSummary[];
  selected: string | null;
  onSelect: (key: string) => void;
  runtime: Runtime | null;
}

/** Records that an automatic test left behind; they are not somebody's invention. */
export const isTestProject = (key: string) => /^(TEST|PRJ-E2E)-/.test(key);

/** The frame around every screen: where you are, which invention is open and all of its steps. */
export function Shell({
  view,
  onView,
  projects,
  selected,
  onSelect,
  runtime,
  steps,
  children,
}: ShellProps & { steps?: ReactNode; children: ReactNode }) {
  const [menu, setMenu] = useState(false);
  const offered = projects.filter(
    (p) => p.project_key === selected || !isTestProject(p.project_key),
  );
  const repeated = (title: string) => offered.filter((p) => p.title === title).length > 1;
  const link = (id: View, label: string, icon: IconName) => (
    <button
      type="button"
      className="side-link"
      aria-current={view === id ? "page" : undefined}
      onClick={() => {
        onView(id);
        setMenu(false);
      }}
    >
      <Icon name={icon} />
      {label}
    </button>
  );
  return (
    <div className={menu ? "app menu-open" : "app"}>
      <aside className="side">
        <div className="brand">
          <span className="brand-mark" aria-hidden>
            A
          </span>
          <div>
            <strong>ARIES</strong>
            <small>Patent taslaklama</small>
          </div>
          <button
            type="button"
            className="menu-button"
            aria-label="Menü"
            aria-expanded={menu}
            onClick={() => setMenu(!menu)}
          >
            <Icon name="menu" />
          </button>
        </div>
        <div className="side-body">
          <nav className="side-nav" aria-label="Bölümler">
            {link("home", "Ana sayfa", "home")}
            {link("tests", "Testler", "tests")}
            {link("new", "Yeni buluş", "plus")}
          </nav>
          {offered.some((p) => p.project_key === selected) && (
            <div className="side-project">
              <label>
                <span>Açık buluş</span>
                <select value={selected ?? ""} onChange={(e) => onSelect(e.target.value)}>
                  {offered.map((p) => (
                    <option key={p.project_key} value={p.project_key}>
                      {repeated(p.title) ? `${p.title} (${p.project_key})` : p.title}
                    </option>
                  ))}
                </select>
              </label>
              <nav className="side-nav" aria-label="Buluş">
                {link("overview", "Genel bakış", "map")}
                {link("log", "Çalışma kaydı", "log")}
              </nav>
              <div onClick={() => setMenu(false)}>{steps}</div>
            </div>
          )}
        </div>
        {runtime && (
          <p className={runtime.is_mock_llm ? "side-model" : "side-model is-live"}>
            <span className="lamp" aria-hidden />
            <span>
              {runtime.is_mock_llm ? "Deneme modeli" : runtime.llm_model_id}
              <small>
                {runtime.is_mock_llm ? "Gerçek dil modeli bağlı değil" : "Gerçek model bağlı"}
              </small>
            </span>
          </p>
        )}
      </aside>
      <main>{children}</main>
    </div>
  );
}
