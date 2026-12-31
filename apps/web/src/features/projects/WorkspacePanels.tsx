"use client";

import type { ReactNode } from "react";
import { approverName } from "./labels";

export type Tone = "ok" | "wait" | "bad" | "plain";
export type RunAction = (done: string, fn: () => Promise<unknown>) => Promise<boolean>;

/** The reference numeral of an element, drawn like a callout in a patent figure. */
export function Numeral({ value, tone = "plain" }: { value?: string; tone?: Tone }) {
  return (
    <span className={`numeral numeral-${tone}`} aria-hidden={value ? undefined : true}>
      {value ?? "–"}
    </span>
  );
}

export function Tag({ tone = "plain", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`tag tag-${tone}`}>{children}</span>;
}

export function Notice({
  tone,
  children,
  onClose,
}: {
  tone: Tone;
  children: ReactNode;
  onClose?: () => void;
}) {
  return (
    <div className={`notice notice-${tone}`} role={tone === "bad" ? "alert" : "status"}>
      <div>{children}</div>
      {onClose && (
        <button
          type="button"
          className="icon-button"
          aria-label="Bildirimi kapat"
          onClick={onClose}
        >
          ×
        </button>
      )}
    </div>
  );
}

export interface NavItem {
  id: string;
  label: string;
  numeral?: string;
  tone?: Tone;
  note?: string;
  /** A small dot with this explanation. */
  mark?: string;
  depth?: number;
}

export function Navigator({
  title,
  groups,
  selected,
  onSelect,
}: {
  title: string;
  groups: Array<{ label?: string; items: NavItem[] }>;
  selected: string;
  onSelect: (id: string) => void;
}) {
  return (
    <nav className="navigator" aria-label={title}>
      {groups
        .filter((g) => g.items.length > 0)
        .map((group, i) => (
          <div key={group.label ?? i} className="nav-group">
            {group.label && <h2>{group.label}</h2>}
            <ul>
              {group.items.map((item) => (
                <li
                  key={item.id}
                  className={item.depth ? "nav-child" : undefined}
                  style={
                    (item.depth ?? 0) > 1 ? { marginLeft: 23 + (item.depth! - 1) * 18 } : undefined
                  }
                >
                  <button
                    type="button"
                    className="nav-item"
                    aria-current={item.id === selected ? "true" : undefined}
                    onClick={() => onSelect(item.id)}
                  >
                    {item.numeral !== undefined && (
                      <Numeral value={item.numeral} tone={item.tone} />
                    )}
                    <span className="nav-label">{item.label}</span>
                    {item.note && <span className="nav-note">{item.note}</span>}
                    {item.mark && (
                      <span
                        className="nav-mark"
                        role="img"
                        aria-label={item.mark}
                        title={item.mark}
                      />
                    )}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ))}
    </nav>
  );
}

/** The right-hand column: what is being decided, what blocks it, and the decision itself. */
export function Decision({
  title,
  approved,
  children,
  blockers = [],
  action,
  extra,
}: {
  title: string;
  approved?: { by: string; version: number } | null;
  children?: ReactNode;
  blockers?: string[];
  action?: { label: string; onClick: () => void; disabled?: boolean };
  extra?: ReactNode;
}) {
  return (
    <section className="decision" aria-label={title}>
      <h2>{title}</h2>
      {approved && (
        <p className="stamp">
          <strong>Onaylandı</strong>
          <span>
            {approverName(approved.by)}, sürüm {approved.version}
          </span>
        </p>
      )}
      {children}
      {blockers.length > 0 && (
        <ul className="blockers">
          {blockers.map((b) => (
            <li key={b}>{b}</li>
          ))}
        </ul>
      )}
      {action && (
        <button
          type="button"
          className="primary"
          disabled={action.disabled || blockers.length > 0}
          onClick={action.onClick}
        >
          {action.label}
        </button>
      )}
      {extra}
    </section>
  );
}

export function Field({
  label,
  children,
  wide,
}: {
  label: string;
  children: ReactNode;
  wide?: boolean;
}) {
  return (
    <label className={wide ? "field field-wide" : "field"}>
      <span>{label}</span>
      {children}
    </label>
  );
}
