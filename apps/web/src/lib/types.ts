export type Step = "parts" | "questions" | "revision" | "patents" | "definitions" | "plan" | "claims" | "specification";
export type Status = "running" | "waiting" | "done" | "error";

export type Role = "" | "known" | "new" | "dependent";

export interface Part {
  role?: Role;
  name: string;
  function: string;
  relations: string[];
  evidence: string;
  report_numbers?: number[];
  text_name?: string; // name in the document, if another one is used
}

export interface ReportElement {
  number: number;
  text: string;
  is_new: boolean | null;
  novelty?: boolean | null;
  inventive_step?: boolean | null;
  verdict?: string;
  documents?: string[];
  combination?: number[];
  review_required?: boolean;
  conflicts?: string[];
}

export interface SimilarPatent {
  code: string;
  title: string;
  parts: string[]; // parts of the invention with a record in this patent
}

export interface FoundPicture {
  image: string; // base64
  role: "current" | "prior" | "unknown";
  caption: string;
}

export interface ReadFile {
  name: string;
  text: string;
  pictures: FoundPicture[];
  kind: "form" | "report" | "scan" | "";
  scanned_pages: number;
  report: { title: string; elements: ReportElement[]; documents: string[]; review_note?: string } | null;
}

export interface Question {
  part: string;
  kind: "function" | "place" | "general";
  question: string;
}

export interface InventorAnswer extends Question {
  answer: string;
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
  match_kind?: string;
  function_overlap?: number;
}

export interface Option {
  text: string;
  warnings: string[];
  source_ids?: string[];
  scope?: "chosen" | "all"; // from the similar patents or from the whole database
}

export interface Suggestion {
  name: string;
  element: Part;
  records: CorporateRecord[];
  options: Option[];
  patents?: string[]; // the similar patents that the expert chose
  problems: string[];
}

export interface Definition {
  name: string;
  text: string;
  source_ids?: string[];
}

export type ClaimStyle = "characterized" | "two_part";

/** A common name in claim 1 for parts that replace each other. */
export interface GeneralName {
  name: string;
  text: string;
  members: string[];
}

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

export interface EvidenceNote {
  text: string;
  source: string;
  kind: "current_invention" | "prior_art";
}

export interface ReviewResolution {
  issue_id: string;
  evidence: string;
  reason: string;
}

export interface ReviewIssue {
  id: string;
  code: string;
  location: string;
  quote: string;
  explanation: string;
  resolvable: boolean;
  resolved: boolean;
  source_scope: "current" | "background" | "specification";
  resolution?: ReviewResolution;
}

export interface Review {
  fingerprint: string;
  checked: boolean;
  passed: boolean;
  issues: ReviewIssue[];
}

export interface ClaimSource {
  claim: number;
  element: string;
  reference: string;
  report_numbers: number[];
  corporate_source_ids: string[];
  evidence: string;
  evidence_in_source: boolean;
}

export interface DraftState {
  text?: string;
  candidates?: Part[];
  dropped?: string[];
  left_out?: Record<string, string>; // parts that are not ticked: name -> reason
  revised_left_out?: Record<string, string>; // the same for the parts from the answers
  elements?: Part[];
  report?: ReportElement[];
  report_unclear?: number[];
  report_review_note?: string;
  general_proposal?: Partial<GeneralName>;
  general?: Partial<GeneralName>;
  plan_warnings?: string[];
  plan_decision_reason?: string;
  questions?: Question[];
  answers?: InventorAnswer[];
  revised?: Part[];
  changed?: string[];
  patents?: SimilarPatent[];
  chosen_patents?: string[];
  suggestions?: Suggestion[];
  definitions?: Definition[];
  plan?: Plan;
  style?: ClaimStyle;
  claims?: Claim[];
  references?: Record<string, string>;
  problems?: string[];
  specification?: Section[];
  claims_review?: Review;
  specification_review?: Review;
  claim_resolutions?: ReviewResolution[];
  specification_resolutions?: ReviewResolution[];
  expert_evidence?: EvidenceNote[];
  claim_traceability?: ClaimSource[];
  specification_approved?: boolean;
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
  suggested?: boolean; // proposed by the model, not accepted yet
}

export interface FigureLabel {
  text: string; // as printed in the picture
  name: string; // the part it means, "" = paint it over
  text_new: string;
  keep: boolean;
}

export interface Figure {
  labels: FigureLabel[] | null; // null: not read yet
  id: number;
  number: number;
  caption: string;
  detail: number; // 0: the picture as sent, 1..3: line drawing
  is_line: boolean; // the picture as sent is already a line drawing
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
  uses_cloud: boolean;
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
  cloud_model: string; // empty: no key, so no cloud model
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
  specifications?: { version: number; sections: Section[]; validation: Review; approved: boolean; created_at: string }[];
}
