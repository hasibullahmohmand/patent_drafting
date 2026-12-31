"use client";

import { useState } from "react";
import type { DocumentRole } from "@/lib/api";
import { Icon, type IconName } from "@/features/shell/Icon";

export interface InputFile {
  id: string;
  name: string;
  /** Why the file could not be read. */
  problem?: string;
}

/** What the expert has in hand when the drafting starts. */
export const INPUTS: Array<{
  role: DocumentRole;
  label: string;
  hint: string;
  accept: string;
  icon: IconName;
}> = [
  {
    role: "research_report",
    label: "Araştırma raporu",
    hint: "Word veya PDF",
    accept: ".docx,.pdf,.txt,.md",
    icon: "file",
  },
  {
    role: "inventor_qa",
    label: "Soru-cevap",
    hint: "Buluşçunun yanıtları ve görüşme notları",
    accept: ".docx,.pdf,.txt,.md",
    icon: "talk",
  },
  {
    role: "technical_drawing",
    label: "Görseller",
    hint: "PNG, JPG veya çizim dosyası",
    accept: ".png,.jpg,.jpeg,.svg,.dxf,.stl,.step,.stp",
    icon: "image",
  },
];

export function InputZones({
  files,
  busy,
  onAdd,
  onRemove,
  onOpen,
}: {
  files: Partial<Record<DocumentRole, InputFile[]>>;
  busy: boolean;
  onAdd: (role: DocumentRole, files: File[]) => void;
  onRemove?: (id: string) => void;
  onOpen?: (id: string) => void;
}) {
  const [over, setOver] = useState<DocumentRole | null>(null);
  return (
    <div className="zones">
      {INPUTS.map(({ role, label, hint, accept, icon }) => {
        const own = files[role] ?? [];
        return (
          <section
            key={role}
            aria-label={label}
            className={["zone", own.length && "zone-filled", over === role && "zone-over"]
              .filter(Boolean)
              .join(" ")}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(role);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node)) setOver(null);
            }}
            onDrop={(e) => {
              e.preventDefault();
              setOver(null);
              if (!busy && e.dataTransfer.files.length) onAdd(role, [...e.dataTransfer.files]);
            }}
          >
            <span className="zone-icon">
              <Icon name={own.length ? "check" : icon} size={26} />
            </span>
            <h2>{label}</h2>
            <p>{hint}</p>
            <ul>
              {own.map((f) => (
                <li key={f.id}>
                  {onOpen ? (
                    <button type="button" className="link" onClick={() => onOpen(f.id)}>
                      {f.name}
                    </button>
                  ) : (
                    <span>{f.name}</span>
                  )}
                  {f.problem && <small>{f.problem}</small>}
                  {onRemove && (
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={`${f.name} dosyasını çıkar`}
                      disabled={busy}
                      onClick={() => onRemove(f.id)}
                    >
                      ×
                    </button>
                  )}
                </li>
              ))}
            </ul>
            <label className="zone-pick">
              <input
                type="file"
                multiple
                accept={accept}
                aria-label={`${label} seç`}
                disabled={busy}
                onChange={(e) => {
                  if (e.target.files?.length) onAdd(role, [...e.target.files]);
                  e.target.value = "";
                }}
              />
              {own.length ? "Dosya ekle" : "Dosya seç veya buraya bırak"}
            </label>
          </section>
        );
      })}
    </div>
  );
}
