"use client";

import { useState } from "react";
import { PHASES, STATUS_LABEL, type NodeStatus } from "@/features/projects/flow";
import { Icon } from "./Icon";

export const finishedCount = (ids: Array<{ id: string }>, statuses: Record<string, NodeStatus>) =>
  ids.filter((n) => ["done", "skipped"].includes(statuses[n.id])).length;

/** All 26 steps, always in reach. The phase you work in is open; the others open on a click. */
export function StepList({
  statuses,
  current,
  phase,
  onOpen,
}: {
  statuses: Record<string, NodeStatus>;
  current: string | null;
  phase: string;
  onOpen: (id: string) => void;
}) {
  const [toggled, setToggled] = useState<{ phase: string; open: string | null }>({
    phase,
    open: phase,
  });
  // Moving to another phase opens that phase, whatever was open before.
  const open = toggled.phase === phase ? toggled.open : phase;
  return (
    <nav className="flow" aria-label="Akış adımları">
      {PHASES.map((p) => {
        const count = finishedCount(p.nodes, statuses);
        return (
          <section key={p.id} data-phase={p.id}>
            <button
              type="button"
              className="flow-phase"
              aria-expanded={open === p.id}
              onClick={(e) => {
                e.stopPropagation();
                setToggled({ phase, open: open === p.id ? null : p.id });
              }}
            >
              <span className="swatch" aria-hidden />
              <span className="grow">{p.label}</span>
              <span className="count">
                {count}/{p.nodes.length}
              </span>
              <Icon name="down" size={14} />
            </button>
            {open === p.id && (
              <ol>
                {p.nodes.map((n) => (
                  <li key={n.id} className={`is-${statuses[n.id]}`}>
                    <button
                      type="button"
                      aria-current={n.id === current ? "step" : undefined}
                      onClick={() => onOpen(n.id)}
                    >
                      <span className="dot" aria-hidden />
                      <span className="grow">{n.label}</span>
                      {["turn", "partial", "stale", "failed"].includes(statuses[n.id]) ? (
                        <em>{STATUS_LABEL[statuses[n.id]]}</em>
                      ) : (
                        <span className="visually-hidden">{STATUS_LABEL[statuses[n.id]]}</span>
                      )}
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </section>
        );
      })}
    </nav>
  );
}
