import type { ReportElement, Role } from "./types";

export function reportRole(item: ReportElement): Role {
  if (item.review_required || item.combination?.length) return "";
  if (item.novelty === false) return "known";
  if (item.novelty === true && item.inventive_step === false) return "dependent";
  if ((item.novelty === true && item.inventive_step === true) ||
      (item.novelty == null && item.inventive_step == null && item.is_new === true)) return "new";
  return "";
}

export function reportLabel(item: ReportElement): string {
  if (item.review_required) return "Uzman incelemesi gerekli";
  if (item.novelty == null && item.inventive_step == null)
    return item.is_new === true ? "Yenilik ve buluş basamağı var" : "Karar ayrımı okunamadı; uzman incelemeli";
  const label = (value: boolean | null | undefined) => value == null ? "belirsiz" : value ? "var" : "yok";
  return `Yenilik: ${label(item.novelty)} · Buluş basamağı: ${label(item.inventive_step)}`;
}
