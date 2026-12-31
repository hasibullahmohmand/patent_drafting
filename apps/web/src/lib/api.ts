/** Typed API client wired to all real FastAPI endpoints with Bearer auth (V1 Integrated). */

export type DataClassification = "restricted" | "internal" | "public" | "unknown";

export interface ProjectSummary {
  project_key: string;
  title: string;
  owner_id: string;
  technical_field: string | null;
  data_classification: DataClassification;
  lifecycle_state: string;
  workflow_stage: string;
  waiting_for_expert: boolean;
  sources_count?: number;
  latest_analysis_version?: number | null;
  latest_analysis_status?: string | null;
  latest_strategy_version?: number | null;
  latest_draft_version?: number | null;
  latest_draft_status?: string | null;
  stale_nodes?: string[];
}

export interface CreateProjectPayload {
  project_key: string;
  title: string;
  technical_field?: string;
  known_patent?: string;
  data_classification?: DataClassification;
}

export interface SourceUploadResponse {
  source_id: string;
  version: number;
  sha256: string;
  parse_status: string;
  missing_text_pages: number[];
  span_count: number;
  suggested_role?: DocumentRole | null;
  role_needs_confirmation?: boolean;
  spans: Array<{
    span_id: string;
    source_id: string;
    page_number: number | null;
    section: string | null;
    text: string;
  }>;
}

export interface Evidence {
  source_reference: {
    source_id: string;
    original_location?: string | null;
    page_number?: number | null;
    paragraph_number?: number | null;
    figure_number?: string | null;
  };
  evidence_type?: string;
  excerpt?: string | null;
}

export interface ElementRecord {
  parent_element_id?: string | null;
  element_id: string;
  canonical_name: string;
  category: string;
  aliases?: string[];
  alternatives?: string[];
  reference_numbers: string[];
  technical_function: string | null;
  status: string;
  expert_decision: string;
  freshness: string;
  properties?: Array<{
    property_id: string;
    name: string;
    value: string;
    condition?: string | null;
    status: string;
  }>;
  evidence: Evidence[];
}

export interface AnalysisResponse {
  analysis: {
    id: number;
    version_number: number;
    status: string;
    approved_by: string | null;
    snapshot: {
      title: string;
      summary?: string | null;
      elements: ElementRecord[];
      propositions: Array<{
        proposition_id: string;
        subject_element_id: string;
        predicate: string;
        object_value: string;
        target_element_id?: string | null;
        condition?: string | null;
        status: string;
        evidence?: Evidence[];
      }>;
      grounded_statements?: Array<{
        statement_id: string;
        kind: string;
        text: string;
        status: string;
        evidence?: Evidence[];
      }>;
    };
  } | null;
  reconciliation_issues?: Array<{
    issue_id: string;
    kind: string;
    description: string;
  }>;
  dependency_nodes: Array<{
    node_key: string;
    node_type: string;
    version_number: number;
    stale: boolean;
  }>;
}

export type TermStatus =
  "corporate_exact" | "corporate_name_only" | "corporate_suggested" | "no_corporate_source";

/** The patents nearest to the invention, those the expert ticked, or every corporate patent. */
export type SearchScope = "nearest" | "chosen" | "all";

export interface SearchChoice {
  scope: SearchScope;
  patentCount: number;
  patents: string[];
}

export interface NearestPatent {
  file_name: string;
  title: string;
  rank: number;
  score: number;
  element_count: number;
  shared_elements: string[];
  element_names: string[];
}

export interface SelectedPatent {
  file_name: string;
  title: string;
  rank: number;
  score: number;
}

export interface RetrievalAndTerminologyResponse {
  retrieval_runs: Array<{
    id: number;
    element_id: string;
    method: string;
    representation_type: "A" | "B" | "C";
    corpus_fingerprint?: string;
    query_payload?: {
      term_status?: TermStatus;
      no_suitable_match?: boolean;
      selected_patents?: SelectedPatent[];
      search_scope?: SearchScope;
      patent_count?: number;
      widened?: boolean;
      excluded_patents?: string[];
      reranker?: string | null;
    };
    results: Array<{
      definition_id: number;
      match_kind?: string;
      unmatched_limitations?: string[];
      source_file_name: string;
      suggested_term: string;
      corporate_definition: string;
      retrieval_rank: number;
      suitability_verdict: string;
      suitability_rationale: string;
      retrieval_method?: string;
      lexical_rank?: number | null;
      lexical_score?: number | null;
      dense_rank?: number | null;
      dense_similarity?: number | null;
      fused_score?: number | null;
      rerank_score?: number | null;
      selected_patent_rank?: number | null;
      excel_sheet_name?: string | null;
      excel_row_number?: number | null;
    }>;
  }>;
  terminology_decisions: Array<{
    id: number;
    analysis_version_id: number;
    source_basis: string;
    element_id: string;
    canonical_term: string;
    definition_text: string;
    status: string;
    version_number: number;
    approved_by: string | null;
  }>;
}

export interface ClaimsStateResponse {
  draft: {
    id: number;
    version_number: number;
    status: string;
    approved_by: string | null;
    claims: Array<{
      claim_id: string;
      claim_number: number;
      is_independent: boolean;
      depends_on_claim_ids: string[];
      assembled_text: string;
      modules: Array<{
        module_id: string;
        text: string;
        element_ids: string[];
        target_ids?: string[];
      }>;
    }>;
    validation_summary: {
      passed?: boolean;
      issues?: Array<{
        rule_id: string;
        severity: string;
        message: string;
        claim_id?: string | null;
      }>;
    };
    critic_summary?: {
      suggestions?: Array<{
        claim_id: string;
        category: string;
        suggestion: string;
        rationale?: string | null;
      }>;
    };
  } | null;
  stale_nodes: string[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    detail: string,
  ) {
    super(detail);
  }
}

function readDetail(body: string): string {
  try {
    const { detail } = JSON.parse(body) as { detail?: unknown };
    return typeof detail === "string" ? detail : body;
  } catch {
    return body;
  }
}

function authHeaders(token?: string): Record<string, string> {
  const headers: Record<string, string> = {};
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

/** One exchange with the server, as the test page shows it. */
export interface Exchange {
  method: string;
  path: string;
  status: number;
  duration_ms: number;
  sent: string | null;
  received: string;
}

let watcher: ((exchange: Exchange) => void) | null = null;

/** The test page listens in while it runs; pass null to stop. */
export function watchExchanges(listener: typeof watcher) {
  watcher = listener;
}

async function exchange(path: string, options: RequestInit): Promise<Response> {
  const started = performance.now();
  const response = await fetch(`${API_BASE}${path}`, options);
  if (watcher) {
    const listener = watcher;
    const text = /json|text/.test(response.headers.get("content-type") ?? "")
      ? await response.clone().text()
      : "(dosya)";
    const body = options.body;
    listener({
      method: options.method ?? "GET",
      path,
      status: response.status,
      duration_ms: performance.now() - started,
      sent:
        typeof body === "string"
          ? body
          : body instanceof FormData
            ? `Dosya: ${(body.get("file") as File | null)?.name ?? ""}`
            : null,
      received: text,
    });
  }
  return response;
}

async function requestJson<T>(path: string, options: RequestInit = {}, token?: string): Promise<T> {
  const response = await exchange(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(token),
      ...(options.headers ?? {}),
    },
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new ApiError(response.status, readDetail(detail));
  }
  return (await response.json()) as T;
}

export async function listProjects(token?: string): Promise<ProjectSummary[]> {
  const data = await requestJson<{ projects: ProjectSummary[] }>(
    "/projects",
    { method: "GET" },
    token,
  );
  return data.projects;
}

export async function getProject(projectKey: string, token?: string): Promise<ProjectSummary> {
  return requestJson<ProjectSummary>(
    `/projects/${encodeURIComponent(projectKey)}`,
    { method: "GET" },
    token,
  );
}

export async function createProject(
  payload: CreateProjectPayload,
  token?: string,
): Promise<ProjectSummary> {
  return requestJson<ProjectSummary>(
    "/projects",
    { method: "POST", body: JSON.stringify(payload) },
    token,
  );
}

export type DocumentRole =
  | "research_report"
  | "invention_disclosure"
  | "inventor_qa"
  | "technical_drawing"
  | "prior_art_reference"
  | "reference_specification"
  | "expert_statement";

export async function uploadSource(
  projectKey: string,
  file: File,
  token?: string,
  sourceRole?: DocumentRole,
): Promise<SourceUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  const qs = sourceRole ? `?source_role=${encodeURIComponent(sourceRole)}` : "";
  const response = await exchange(`/projects/${encodeURIComponent(projectKey)}/sources${qs}`, {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new ApiError(response.status, readDetail(detail));
  }
  return (await response.json()) as SourceUploadResponse;
}

export interface AgentArtifact {
  artifact_type: string;
  artifact_key: string;
  freshness: string;
  payload: Record<string, unknown>;
}

/** How the extraction was checked against the documents. */
export interface ExtractionRecord {
  evidence_checks?: Array<{
    kind: "element" | "relation";
    name: string;
    outcome: "verified" | "relocated" | "no_quote" | "figure_only" | "rejected";
    note: string;
  }>;
  excluded_candidates?: Array<{ name: string; reason: string }>;
  figures_sent?: string[];
  notes?: string[];
  feedback?: string;
  prompt?: string;
}

/** The two separate origins of a proposed definition, and how they were joined. */
export interface DefinitionRecord {
  canonical_term: string;
  general_concept_definition: string | null;
  case_specific_definition: string | null;
  proposed_definition: string | null;
  general: {
    definition_ids: number[];
    not_transferable: string[];
    note: string | null;
  } | null;
  case: { quotes: string[]; conflicts: string[]; note: string | null } | null;
  synthesis: { omitted_general_points: string[]; note: string | null } | null;
}

export async function listAgentArtifacts(
  projectKey: string,
  token?: string,
  artifactType?: string,
) {
  const qs = artifactType ? `?artifact_type=${encodeURIComponent(artifactType)}` : "";
  return requestJson<{ artifacts: AgentArtifact[] }>(
    `/projects/${encodeURIComponent(projectKey)}/artifacts${qs}`,
    { method: "GET" },
    token,
  );
}

export interface ActionProgress {
  active: boolean;
  action?: string;
  stage?: string | null;
  elapsed_ms?: number;
  finished_nodes?: number;
  llm_calls?: number;
  /** The model provider takes no more requests for now; the server waits and goes on. */
  rate_limited?: boolean;
}

/** What the server is doing for this project right now. */
export async function getProgress(projectKey: string, token?: string) {
  return requestJson<ActionProgress>(
    `/projects/${encodeURIComponent(projectKey)}/progress`,
    { method: "GET" },
    token,
  );
}

/** Extract the elements again; `feedback` tells the model what the expert wants changed. */
export async function runExtraction(projectKey: string, token?: string, feedback = "") {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/extract`,
    { method: "POST", body: JSON.stringify({ feedback }) },
    token,
  );
}

export async function getAnalysis(projectKey: string, token?: string): Promise<AnalysisResponse> {
  return requestJson<AnalysisResponse>(
    `/projects/${encodeURIComponent(projectKey)}/analysis`,
    { method: "GET" },
    token,
  );
}

export interface AnalysisReviewPayload {
  updated_functions?: Record<string, string>;
  updated_parents?: Record<string, string | null>;
  title?: string;
  summary?: string;
  /** Number of this invention in the corporate corpus; hidden from the search. */
  known_patent?: string;
  renamed_elements?: Record<string, string>;
  /** Reference numeral by element id; empty lets the program give the next free one. */
  updated_numerals?: Record<string, string>;
  updated_properties?: Record<string, string>;
  updated_propositions?: Record<string, string>;
  rejected_element_ids?: string[];
  rejected_proposition_ids?: string[];
  rejected_statement_ids?: string[];
  added_elements?: Array<{
    canonical_name: string;
    technical_function: string;
    reference_number?: string;
  }>;
  added_properties?: Array<{ element_id: string; name: string; value: string; unit?: string }>;
  added_propositions?: Array<{
    subject_element_id: string;
    predicate: string;
    object_value: string;
    target_element_id?: string;
    condition?: string;
  }>;
}

export async function reviewAnalysis(
  projectKey: string,
  payload: AnalysisReviewPayload,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/analysis/review`,
    { method: "POST", body: JSON.stringify(payload) },
    token,
  );
}

export async function runCorporateRetrieval(
  projectKey: string,
  token?: string,
  representationType: "A" | "B" | "C" = "B",
  choice: SearchChoice = { scope: "nearest", patentCount: 10, patents: [] },
) {
  const query = new URLSearchParams({
    representation_type: representationType,
    search_scope: choice.scope,
    patent_count: String(choice.patentCount),
  });
  if (choice.scope === "chosen") for (const p of choice.patents) query.append("patent", p);
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/retrieval?${query}`,
    { method: "POST" },
    token,
  );
}

export async function listNearestPatents(projectKey: string, token?: string) {
  return requestJson<{ patents: NearestPatent[]; excluded_patents: string[] }>(
    `/projects/${encodeURIComponent(projectKey)}/nearest-patents`,
    { method: "GET" },
    token,
  );
}

export async function getRetrievalAndTerminology(
  projectKey: string,
  token?: string,
): Promise<RetrievalAndTerminologyResponse> {
  return requestJson<RetrievalAndTerminologyResponse>(
    `/projects/${encodeURIComponent(projectKey)}/retrieval`,
    { method: "GET" },
    token,
  );
}

export async function reviewTerminology(
  projectKey: string,
  payload: {
    element_id: string;
    canonical_term: string;
    definition_text: string;
    decision: "approved" | "rejected";
    selected_definition_id?: number;
  },
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/terminology/review`,
    { method: "POST", body: JSON.stringify(payload) },
    token,
  );
}

/** A new claim plan; `feedback` says what should be different from the current one. */
export async function planClaims(projectKey: string, feedback: string, token?: string) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/strategy/plan`,
    { method: "POST", body: JSON.stringify({ feedback }) },
    token,
  );
}

export async function assembleClaims(
  projectKey: string,
  targets: Array<{
    target_id: string;
    title: string;
    priority: string;
    element_ids: string[];
  }>,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/strategy/assemble`,
    { method: "POST", body: JSON.stringify({ targets }) },
    token,
  );
}

export async function getClaims(projectKey: string, token?: string): Promise<ClaimsStateResponse> {
  return requestJson<ClaimsStateResponse>(
    `/projects/${encodeURIComponent(projectKey)}/claims`,
    { method: "GET" },
    token,
  );
}

export async function editClaimModule(
  projectKey: string,
  claimId: string,
  moduleId: string,
  newText: string,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/claims/${encodeURIComponent(claimId)}/modules`,
    {
      method: "PUT",
      body: JSON.stringify({ module_id: moduleId, new_text: newText }),
    },
    token,
  );
}

export async function approveFinalDraft(projectKey: string, token?: string) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/claims/approve`,
    { method: "POST" },
    token,
  );
}

export async function returnWorkflowStage(projectKey: string, stage: string, token?: string) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/workflow/return`,
    { method: "POST", body: JSON.stringify({ stage }) },
    token,
  );
}

export type ExportKind = "claims" | "specification";

export async function fetchExport(
  projectKey: string,
  kind: ExportKind,
  token?: string,
): Promise<Blob> {
  const response = await exchange(`/projects/${encodeURIComponent(projectKey)}/${kind}/export`, {
    method: "GET",
    headers: authHeaders(token),
  });
  if (!response.ok) throw new ApiError(response.status, readDetail(await response.text()));
  return response.blob();
}

export async function fetchSourceImage(
  projectKey: string,
  sourceKey: string,
  token?: string,
): Promise<Blob> {
  const response = await exchange(
    `/projects/${encodeURIComponent(projectKey)}/sources/${encodeURIComponent(sourceKey)}/image`,
    { method: "GET", headers: authHeaders(token) },
  );
  if (!response.ok) throw new ApiError(response.status, readDetail(await response.text()));
  return response.blob();
}

/** Fetched with the Authorization header, which a plain link could not send. */
export async function downloadExport(
  projectKey: string,
  kind: ExportKind,
  token?: string,
): Promise<void> {
  const url = URL.createObjectURL(await fetchExport(projectKey, kind, token));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${projectKey}_${kind === "claims" ? "claims" : "full_patent"}.docx`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// --- Full Architecture API Client Extensions (Packages 2, 4, 6, 7, 8, 11, 12, 13) ---

export async function listSources(projectKey: string, token?: string) {
  return requestJson<{
    sources: Array<{
      id: number;
      source_key: string;
      file_name: string;
      parse_status: string;
      version: number;
      source_role?: DocumentRole;
      parent_source_key?: string | null;
    }>;
    invention_span_ids: string[];
    parsed_documents: Array<{
      source_id: number;
      parse_status: string;
      notes?: string | null;
      spans: Array<{
        span_id: string;
        text: string;
        page_number: number | null;
        paragraph_number: number | null;
      }>;
    }>;
  }>(`/projects/${encodeURIComponent(projectKey)}/sources`, { method: "GET" }, token);
}

export async function runVisualAnalysis(
  projectKey: string,
  payload: { source_id: string; figure_number?: string; caption_or_hints?: string },
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/visual-analyses`,
    { method: "POST", body: JSON.stringify(payload) },
    token,
  );
}

export async function listVisualAnalyses(projectKey: string, token?: string) {
  return requestJson<{
    visual_analyses: Array<{
      id: number;
      source_id: number;
      figure_number: string;
      observations: Array<{
        observation_id: string;
        label: string;
        reference_number?: string | null;
        matched_element_id?: string | null;
        certainty: string;
      }>;
      cross_modal_findings: Array<{ finding_id: string; kind: string; description: string }>;
    }>;
  }>(`/projects/${encodeURIComponent(projectKey)}/visual-analyses`, { method: "GET" }, token);
}

export async function runPriorArtAnalysis(
  projectKey: string,
  payload: { reference_doc_label: string; reference_text: string },
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/prior-art`,
    { method: "POST", body: JSON.stringify(payload) },
    token,
  );
}

export async function listPriorArtAnalyses(projectKey: string, token?: string) {
  return requestJson<{
    prior_art_analyses: Array<{
      id: number;
      reference_doc_label: string;
      status: string;
      comparison_matrix: Array<{
        invention_feature: string;
        comparison_status: string;
        rationale: string;
      }>;
      distinguishing_candidates: Array<{ candidate_id: string; feature_summary: string }>;
    }>;
  }>(`/projects/${encodeURIComponent(projectKey)}/prior-art`, { method: "GET" }, token);
}

export async function approvePriorArt(projectKey: string, priorArtId: number, token?: string) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/prior-art/${priorArtId}/approve`,
    { method: "POST" },
    token,
  );
}

export async function getStrategyAlternatives(projectKey: string, token?: string) {
  return requestJson<{
    alternatives: Array<{
      alternative_id: string;
      label: string;
      scope_profile: string;
      rationale: string;
      targets: Array<{
        target_id: string;
        title: string;
        priority: string;
        claim_category: string;
        is_independent_target: boolean;
        depends_on_target_ids: string[];
        element_ids: string[];
        characterizing_element_ids?: string[];
        features?: Array<{ text: string; quotes: string[] }>;
        alternative_group?: string | null;
        rationale?: string | null;
      }>;
    }>;
    warnings: string[];
    notes: string[];
    planned: boolean;
    can_plan?: boolean;
  }>(`/projects/${encodeURIComponent(projectKey)}/strategy/alternatives`, { method: "GET" }, token);
}

export async function generateSpecification(
  projectKey: string,
  jurisdiction: "TR-SMK" | "EP-EPC" | "USPTO" = "TR-SMK",
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/specification`,
    { method: "POST", body: JSON.stringify({ jurisdiction }) },
    token,
  );
}

export async function getSpecification(projectKey: string, token?: string) {
  return requestJson<{
    specification: {
      id: number;
      version_number: number;
      jurisdiction: string;
      status: string;
      approved_by: string | null;
      claim_draft_id: number;
      sections: Array<{
        section_key: string;
        title: string;
        content: string;
        stale?: boolean;
        notes?: string[];
        quotes?: string[];
      }>;
      validation_summary: {
        passed?: boolean;
        issues?: Array<{
          rule_id: string;
          message: string;
          severity?: string;
          section_key?: string | null;
        }>;
      };
    } | null;
  }>(`/projects/${encodeURIComponent(projectKey)}/specification`, { method: "GET" }, token);
}

export async function editSpecificationSection(
  projectKey: string,
  sectionKey: string,
  content: string,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/specification/sections`,
    { method: "PUT", body: JSON.stringify({ section_key: sectionKey, content }) },
    token,
  );
}

export async function approveSpecification(projectKey: string, token?: string) {
  return requestJson<Record<string, unknown>>(
    `/projects/${encodeURIComponent(projectKey)}/specification/approve`,
    { method: "POST" },
    token,
  );
}

export async function listRecomputeEvents(projectKey: string, token?: string) {
  return requestJson<{
    recompute_events: Array<{
      id: number;
      trigger_action: string;
      changed_node_keys: string[];
      stale_node_keys: string[];
    }>;
  }>(`/projects/${encodeURIComponent(projectKey)}/recompute-events`, { method: "GET" }, token);
}

export async function listJobs(projectKey: string, token?: string) {
  return requestJson<{
    jobs: Array<{
      id: number;
      job_type: string;
      status: string;
      attempt_count: number;
      input_version: number;
    }>;
  }>(`/projects/${encodeURIComponent(projectKey)}/jobs`, { method: "GET" }, token);
}

// --- Expert decisions added for the architecture guide ---

const projectPath = (projectKey: string, rest: string) =>
  `/projects/${encodeURIComponent(projectKey)}/${rest}`;

const send = (method: string, body?: unknown): RequestInit => ({
  method,
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
});

export async function changeSourceRole(
  projectKey: string,
  sourceKey: string,
  sourceRole: DocumentRole,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    projectPath(projectKey, `sources/${encodeURIComponent(sourceKey)}/role`),
    send("PATCH", { source_role: sourceRole, reason: "Uzman düzeltmesi" }),
    token,
  );
}

export interface WorkflowCheckpoint {
  current_stage: string;
  waiting_for_expert: boolean;
  state_payload: {
    stage_statuses?: Record<string, string>;
    stage_notes?: Record<string, string>;
  };
}

export async function advanceWorkflow(
  projectKey: string,
  options: {
    paraphrase_claims: boolean;
    paraphrase_specification: boolean;
    acknowledge_critic: boolean;
  },
  token?: string,
) {
  // A decision id tells the workflow that the expert has read the critic's findings.
  const query = options.acknowledge_critic ? `?decision_id=${crypto.randomUUID()}` : "";
  return requestJson<WorkflowCheckpoint>(
    projectPath(projectKey, `workflow/advance${query}`),
    send("POST", {
      paraphrase_claims: options.paraphrase_claims,
      paraphrase_specification: options.paraphrase_specification,
    }),
    token,
  );
}

export interface ClaimExpressionModule {
  claim_id: string;
  claim_number: number;
  module_id: string;
  current_text: string;
  options: Array<{
    option_id: string;
    text: string;
    scope_note: string;
    origin: string;
    has_uncorporate_terms: boolean;
    term_sources: Array<{ term: string; status: TermStatus; source_label: string | null }>;
  }>;
}

export async function listClaimExpressions(projectKey: string, token?: string) {
  return requestJson<{ draft_version: number | null; modules: ClaimExpressionModule[] }>(
    projectPath(projectKey, "claims/expressions"),
    send("GET"),
    token,
  );
}

export async function selectClaimExpression(projectKey: string, optionId: string, token?: string) {
  return requestJson<Record<string, unknown>>(
    projectPath(projectKey, "claims/expressions/select"),
    send("POST", { option_id: optionId }),
    token,
  );
}

export interface CorporatePromotion {
  id: number;
  source_element_id: string;
  canonical_term: string;
  definition_text: string;
  decision_status: string;
  version_number: number;
}

export async function listPromotions(projectKey: string, token?: string) {
  return requestJson<{ promotions: CorporatePromotion[] }>(
    projectPath(projectKey, "corporate-promotions"),
    send("GET"),
    token,
  );
}

export async function promoteTerm(
  projectKey: string,
  payload: {
    element_id: string;
    canonical_term: string;
    definition_text: string;
    data_classification: DataClassification;
    definition_revision_reason?: string;
  },
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    projectPath(projectKey, "corporate-promotions"),
    send("POST", payload),
    token,
  );
}

export async function rejectPromotion(
  projectKey: string,
  promotionId: number,
  reason: string,
  token?: string,
) {
  return requestJson<Record<string, unknown>>(
    projectPath(projectKey, `corporate-promotions/${promotionId}/reject`),
    send("POST", { reason }),
    token,
  );
}

interface Ratio {
  numerator: number;
  denominator: number;
  value: number | null;
}

export interface QualityMetrics {
  acceptance_rate: Ratio;
  acceptance_rate_by_kind: Record<string, Ratio>;
  term_consistency: Ratio | null;
  term_violations: string[];
  notes: string[];
}

export async function getQualityMetrics(projectKey: string, token?: string) {
  return requestJson<QualityMetrics>(projectPath(projectKey, "metrics"), send("GET"), token);
}

export interface Runtime {
  is_mock_llm: boolean;
  llm_model_id: string;
  llm_locality: string;
  vision_model_id: string;
  semantic_agents_mode: "llm" | "deterministic";
  run_recording: boolean;
  reads_figures_with_text: boolean;
  corporate_definitions_shared: boolean;
  reranker: string | null;
}

export async function getRuntime(token?: string) {
  return requestJson<Runtime>("/system/runtime", send("GET"), token);
}

export interface LlmCall {
  node: string | null;
  operation: string;
  model_id: string;
  status: string;
  duration_ms: number;
  token_usage: { input_tokens: number; output_tokens: number };
  estimated_cost_usd: number | null;
  sanitized_error_message: string | null;
  system_prompt: string;
  user_prompt: string;
  image_count: number;
  response: string | null;
}

/** What one click did: the workflow nodes that ran and the model calls inside them. */
export interface RunRecord {
  run_id: string;
  action: string;
  started_at: string;
  duration_ms: number;
  status_code: number;
  nodes: Array<{ stage: string; status: string; note: string; duration_ms: number }>;
  llm_calls: LlmCall[];
}

export async function listRuns(projectKey: string, token?: string) {
  return requestJson<{ recording: boolean; runs: RunRecord[] }>(
    projectPath(projectKey, "runs"),
    send("GET"),
    token,
  );
}
