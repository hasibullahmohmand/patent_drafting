export type Step = "parts" | "definitions" | "plan" | "claims";
export type Status = "running" | "waiting" | "done" | "error";

export interface Part {
  name: string;
  function: string;
  relations: string[];
  evidence: string;
}

export interface CorporateRecord {
  source_id: string;
  patent: string;
  title: string;
  element_name: string;
  definition: string;
  same_name: boolean;
  similarity: number;
  approved_memory: boolean;
}

export interface Option {
  text: string;
  warnings: string[];
}

export interface Suggestion {
  name: string;
  element: Part;
  records: CorporateRecord[];
  options: Option[];
  problems: string[];
}

export interface Definition {
  name: string;
  text: string;
}

export type ClaimStyle = "characterized" | "two_part";

export interface Plan {
  independent: string[];
  new: string[];
}

export interface Claim {
  number: number;
  depends_on: number | null;
  text: string;
}

export interface Section {
  title: string;
  paragraphs: string[];
  warnings: string[];
}

export interface DraftState {
  text?: string;
  candidates?: Part[];
  dropped?: string[];
  elements?: Part[];
  suggestions?: Suggestion[];
  definitions?: Definition[];
  plan?: Plan;
  style?: ClaimStyle;
  claims?: Claim[];
  references?: Record<string, string>;
  problems?: string[];
  specification?: Section[];
}

export interface ProjectSummary {
  id: string;
  title: string;
  status: Status;
  step: Step | "done" | "";
  updated_at: string;
}

export interface Mark {
  name: string;
  x: number; // 0..1 from the left
  y: number; // 0..1 from the top
}

export interface Figure {
  id: number;
  number: number;
  caption: string;
  marks: Mark[];
}

export interface TermStatus {
  name: string;
  patents: number;
  alternatives: { name: string; patents: number }[];
}

export interface Metrics {
  approved_definitions: number;
  accepted_unchanged: number;
  durations: { name: string; times: number; average_seconds: number }[];
}

export interface Project extends ProjectSummary {
  figures: Figure[];
  documents: string[];
  progress: { done?: number; total?: number; name?: string };
  error: string;
  state: DraftState;
}

export interface SystemStatus {
  definitions: number;
  patents: number;
  memory: number;
  model: string;
}

export interface MemoryItem {
  id: number;
  element_name: string;
  text: string;
  version: number;
  approved_by: string;
  approved_at: string;
  project: string;
}

export interface History {
  definitions: { element_name: string; version: number; text: string; unchanged: boolean; approved_at: string }[];
  claims: { version: number; claims: Claim[]; problems: string[]; created_at: string }[];
}
