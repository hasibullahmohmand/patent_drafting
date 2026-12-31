// The twelve presentation stages of the research workspace, mapped onto the real LangGraph nodes, the agents
// whose model calls belong to them, and the judge rubrics that evaluate them (stage_judge.v2).
export type StageDef = {
  id: string;
  label: string;
  nodes: string[];
  agents: string[];
  judge: string[];
  kind: "input" | "deterministic" | "agent" | "retrieval" | "checkpoint" | "evaluation";
};

export const STAGES: StageDef[] = [
  { id: "upload", label: "Document Upload", nodes: [], agents: [], judge: [], kind: "input" },
  { id: "processing", label: "Document Processing", nodes: ["invention_analysis"], agents: [], judge: [], kind: "deterministic" },
  { id: "analysis", label: "Invention Analysis", nodes: ["invention_analysis"], agents: [], judge: [], kind: "deterministic" },
  { id: "extraction", label: "Element Extraction", nodes: ["element_extraction", "visual_evidence", "ocr_reference_detection", "visual_localization"], agents: ["element_extraction", "visual_evidence"],
    judge: ["element_extraction", "technical_features"], kind: "agent" },
  { id: "retrieval", label: "Contextual Retrieval", nodes: ["contextual_rag"], agents: [], judge: ["retrieval_relevance"], kind: "retrieval" },
  { id: "approval", label: "Element Approval", nodes: ["element_naming", "element_approval"], agents: ["element_naming"], judge: [], kind: "checkpoint" },
  { id: "knowledge", label: "General & Case-specific Knowledge", nodes: ["knowledge_research"], agents: ["knowledge_research"], judge: ["general_knowledge"], kind: "agent" },
  { id: "definitions", label: "Definition Generation and Selection", nodes: ["definition_alternatives", "definition_selection", "definition_grounding_gate"],
    agents: ["definition_alternatives", "grounding_verifier_definitions"], judge: ["definition_quality"], kind: "checkpoint" },
  { id: "claims", label: "Claims Generation", nodes: ["claims_generation", "claims_grounding_gate"], agents: ["claims_generation", "grounding_verifier_claims", "claims_revision"],
    judge: ["claims"], kind: "agent" },
  { id: "specification", label: "Specification Generation", nodes: ["specification_generation"], agents: ["specification_generation", "specification_revision"],
    judge: ["specification"], kind: "agent" },
  { id: "critic", label: "Critic", nodes: ["critic", "revision"], agents: ["critic"], judge: ["critic_effectiveness"], kind: "agent" },
  { id: "evaluation", label: "Evaluation", nodes: ["finalize"], agents: [], judge: [], kind: "evaluation" },
];

export const JUDGE_STAGES = ["element_extraction", "technical_features", "retrieval_relevance", "general_knowledge", "definition_quality", "claims", "specification", "critic_effectiveness"];

const RANK: Record<string, number> = { failed: 6, awaiting_review: 5, running: 4, done: 3, skipped: 2, offline_recheck: 2, not_in_saved_run: 1, pending: 0 };

export function stageStatus(stage: StageDef, view: any): string {
  if (!view) return stage.id === "upload" ? "pending" : "not_run";
  if (stage.id === "upload") return "done";
  if (stage.id === "evaluation") {
    const ev = view.evaluation;
    if (ev?.status === "running") return "running";
    if (view.state?.final) return ev && ev.status !== "not_evaluated" ? "done" : "done_not_evaluated";
  }
  const steps = (view.steps ?? []).filter((s: any) => stage.nodes.includes(s.node));
  if (!steps.length) return "not_run";
  const statuses = steps.map((s: any) => s.status);
  if (statuses.includes("failed")) return "failed";
  if (statuses.includes("awaiting_review")) return "awaiting_review";
  if (statuses.includes("running")) return "running";
  if (statuses.every((s: string) => ["done", "skipped", "offline_recheck"].includes(s)) && statuses.includes("done")) return "done";
  if (statuses.some((s: string) => s === "done")) return "partial";
  if (statuses.includes("not_in_saved_run")) return "not_in_saved_run";
  return "not_run";
}

export const STATUS_LABEL: Record<string, string> = {
  done: "done", done_not_evaluated: "done · not evaluated", partial: "partly done", awaiting_review: "awaiting review", running: "running",
  failed: "failed", not_run: "not run", pending: "start here", not_in_saved_run: "not in saved run",
};
