import type { Figure } from "./types";

/** Changes whenever the drawn picture changes, so that the browser does not show an old one. */
export function figureVersion(figure: Figure, references: Record<string, string> = {}): string {
  const numerals = Object.fromEntries(Object.entries(references).map(([number, name]) => [name, number]));
  const written = figure.labels?.map((label) => (label.keep ? "*" : numerals[label.name] ?? "")).join(",") ?? "unread";
  return `${figure.detail}-${written}`;
}
