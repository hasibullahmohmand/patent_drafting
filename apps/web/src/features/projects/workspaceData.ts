import {
  listAgentArtifacts,
  getAnalysis,
  getClaims,
  getQualityMetrics,
  getRetrievalAndTerminology,
  getSpecification,
  getStrategyAlternatives,
  listClaimExpressions,
  listPriorArtAnalyses,
  listPromotions,
  listRecomputeEvents,
  listSources,
  listVisualAnalyses,
  type DefinitionRecord,
  type ElementRecord,
  type ExtractionRecord,
  type RetrievalAndTerminologyResponse,
} from "@/lib/api";

type SearchRun = RetrievalAndTerminologyResponse["retrieval_runs"][number];

/** One search per element, the latest, in the order of the elements. */
const newestRuns = (runs: SearchRun[], elements: ElementRecord[]) =>
  elements.flatMap((e) =>
    runs
      .filter((r) => r.element_id === e.element_id)
      .sort((a, b) => b.id - a.id)
      .slice(0, 1),
  );

/** Pictures taken out of a document carry their caption as JSON; other notes are plain text. */
function captionOf(notes?: string | null): string {
  try {
    const caption = (JSON.parse(notes ?? "{}") as { caption?: string }).caption;
    return caption?.trim() ?? "";
  } catch {
    return "";
  }
}

export async function loadWorkspace(key: string, token?: string) {
  const [
    sources,
    visuals,
    analysis,
    priorArt,
    retrieval,
    strategies,
    claims,
    expressions,
    specification,
    promotions,
    metrics,
    events,
    { artifacts },
  ] = await Promise.all([
    listSources(key, token),
    listVisualAnalyses(key, token),
    getAnalysis(key, token),
    listPriorArtAnalyses(key, token),
    getRetrievalAndTerminology(key, token),
    getStrategyAlternatives(key, token),
    getClaims(key, token),
    listClaimExpressions(key, token),
    getSpecification(key, token),
    listPromotions(key, token),
    getQualityMetrics(key, token),
    listRecomputeEvents(key, token),
    listAgentArtifacts(key, token),
  ]);
  const newest = (type: string) =>
    artifacts.filter((a) => a.artifact_type === type).at(-1)?.payload;
  return {
    sources: sources.sources,
    documents: sources.parsed_documents,
    captions: new Map(sources.parsed_documents.map((d) => [d.source_id, captionOf(d.notes)])),
    inventionSpans: new Set(sources.invention_span_ids),
    visuals: visuals.visual_analyses,
    analysis: analysis.analysis,
    issues: analysis.reconciliation_issues ?? [],
    priorArt: priorArt.prior_art_analyses,
    runs: newestRuns(retrieval.retrieval_runs, analysis.analysis?.snapshot.elements ?? []),
    decisions: retrieval.terminology_decisions,
    strategies: strategies.alternatives,
    strategyWarnings: strategies.warnings,
    strategyNotes: strategies.notes,
    strategyPlanned: strategies.planned,
    canPlanClaims: strategies.can_plan ?? false,
    draft: claims.draft,
    staleKeys: claims.stale_nodes,
    expressions: expressions.modules,
    specification: specification.specification,
    promotions: promotions.promotions,
    metrics,
    events: events.recompute_events,
    artifacts,
    knownPatent: String(newest("known_patent")?.patent ?? ""),
    extraction: (newest("extraction_provenance") ?? {}) as ExtractionRecord,
    definitions: (newest("element_definitions")?.definitions_by_element ?? {}) as Record<
      string,
      DefinitionRecord
    >,
  };
}

export type WorkspaceData = Awaited<ReturnType<typeof loadWorkspace>>;

export const STEPS = [
  { id: "sources", label: "Belgeler" },
  { id: "analysis", label: "Teknik inceleme" },
  { id: "terms", label: "Terimler" },
  { id: "claims", label: "Koruma ve istemler" },
  { id: "specification", label: "Tarifname" },
] as const;
export type StepId = (typeof STEPS)[number]["id"];

export const verifiedElements = (d: WorkspaceData): ElementRecord[] =>
  (d.analysis?.snapshot.elements ?? []).filter((e) => e.status === "verified");

/** The newest decision counts, and only for the analysis version on screen. */
export function termDecision(d: WorkspaceData, elementId: string) {
  return d.decisions
    .filter((t) => t.element_id === elementId && t.analysis_version_id === d.analysis?.id)
    .sort((a, b) => b.version_number - a.version_number)[0];
}

export const termsPending = (d: WorkspaceData) =>
  verifiedElements(d).filter((e) => termDecision(d, e.element_id)?.status !== "approved");

export function draftIsCurrent(d: WorkspaceData): boolean {
  return Boolean(
    d.draft &&
    d.draft.status !== "stale" &&
    !d.staleKeys.some((k) => /^(claim_draft|strategy|claim|module|target|term):/.test(k)),
  );
}

export function specificationIsCurrent(d: WorkspaceData): boolean {
  return Boolean(
    d.specification &&
    d.specification.status !== "stale" &&
    d.specification.claim_draft_id === d.draft?.id,
  );
}

export function stepStates(d: WorkspaceData): Record<StepId, "done" | "open" | "stale" | "later"> {
  const analysed = d.analysis?.status === "approved";
  const termsDone = analysed && verifiedElements(d).length > 0 && termsPending(d).length === 0;
  const claimsDone = termsDone && draftIsCurrent(d) && d.draft?.status === "approved";
  const specDone =
    claimsDone && specificationIsCurrent(d) && d.specification?.status === "approved";
  const done: Record<StepId, boolean> = {
    sources: Boolean(d.analysis),
    analysis: analysed,
    terms: termsDone,
    claims: Boolean(claimsDone),
    specification: Boolean(specDone),
  };
  const produced: Record<StepId, boolean> = {
    sources: false,
    analysis: false,
    terms: d.decisions.some((t) => t.status === "approved"),
    claims: Boolean(d.draft),
    specification: Boolean(d.specification),
  };
  const first = STEPS.find((s) => !done[s.id])?.id;
  return Object.fromEntries(
    STEPS.map(({ id }) => [
      id,
      done[id] ? "done" : id === first ? "open" : produced[id] ? "stale" : "later",
    ]),
  ) as Record<StepId, "done" | "open" | "stale" | "later">;
}

/** The model was asked for this element but no wording came back. */
export const isUnwritten = (data: WorkspaceData, elementId: string) => {
  const d = data.definitions[elementId];
  return Boolean(d?.case && !d.proposed_definition);
};

/** Elements with a request that failed on the way, so asking again can help. */
export function definitionsMissing(data: WorkspaceData) {
  return verifiedElements(data).filter((e) => {
    const d = data.definitions[e.element_id];
    return (
      termDecision(data, e.element_id)?.status !== "approved" &&
      [d?.general?.note, d?.case?.note, d?.synthesis?.note].some((note) =>
        /^(Yazılamadı|Model yanıtı alınamadı)/.test(note ?? ""),
      )
    );
  });
}
