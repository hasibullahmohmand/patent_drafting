/** The whole workflow, one entry per step: what it does, what goes in and what came out. */

import type { AgentArtifact, LlmCall, RunRecord } from "@/lib/api";
import {
  CRITIC_CATEGORY,
  SECTION_TITLE,
  STATEMENT_KIND,
  TERM_STATUS,
  findingText,
  issueText,
  questionText,
  roleLabel,
} from "./labels";
import {
  STEPS,
  definitionsMissing,
  draftIsCurrent,
  specificationIsCurrent,
  stepStates,
  termsPending,
  verifiedElements,
  type StepId,
  type WorkspaceData,
} from "./workspaceData";

/** Who does the work in a step. The colour of a step in the interface comes from this. */
export type Kind = "rule" | "model" | "search" | "you";
export const KIND_LABEL: Record<Kind, string> = {
  rule: "Kural",
  model: "Dil modeli",
  search: "Arama",
  you: "Siz",
};

export interface Item {
  title: string;
  detail?: string;
  note?: string;
  tone?: "ok" | "wait" | "bad";
}
export interface FlowData {
  d: WorkspaceData;
  artifacts: AgentArtifact[];
}
export interface FlowNode {
  id: string;
  phase: StepId;
  label: string;
  kind: Kind;
  what: string;
  how: string;
  input?: (f: FlowData) => Item[];
  output?: (f: FlowData) => Item[];
  /** Shown when the step ran and found nothing. */
  nothing?: string;
  /** Not part of every invention, so an empty result is not a gap. */
  optional?: boolean;
}

const payloadOf = (f: FlowData, type: string) =>
  f.artifacts.filter((a) => a.artifact_type === type).at(-1)?.payload;
const list = <T>(value: unknown) => (Array.isArray(value) ? (value as T[]) : []);
const record = <T>(value: unknown) => (value ?? {}) as Record<string, T>;

function newestSources(d: WorkspaceData) {
  const newest = new Map<string, WorkspaceData["sources"][number]>();
  for (const s of d.sources)
    if ((newest.get(s.file_name)?.version ?? 0) < s.version) newest.set(s.file_name, s);
  return [...newest.values()];
}

const OTHERS = ["prior_art_reference", "reference_specification"];
function paragraphs(
  d: WorkspaceData,
  keep: (role?: string) => boolean,
  use: (spanId: string) => boolean = () => true,
): Item[] {
  return newestSources(d)
    .filter((s) => keep(s.source_role))
    .flatMap((s) =>
      (d.documents.find((x) => x.source_id === s.id)?.spans ?? [])
        .filter((p) => use(p.span_id))
        .map((p) => ({
          title: p.text,
          note: `${s.file_name}, ${p.page_number ? `sayfa ${p.page_number}` : `paragraf ${p.paragraph_number ?? "?"}`}`,
        })),
    );
}
/** Exactly the paragraphs that the extraction reads. */
const aboutInvention = (d: WorkspaceData) =>
  paragraphs(
    d,
    (role) => !OTHERS.includes(role ?? ""),
    (id) => d.inventionSpans.has(id),
  );

const elementItems = (d: WorkspaceData, all = false): Item[] =>
  (all ? (d.analysis?.snapshot.elements ?? []) : verifiedElements(d)).map((e) => ({
    title: [e.canonical_name, e.reference_numbers[0] && `(${e.reference_numbers[0]})`]
      .filter(Boolean)
      .join(" "),
    detail: e.technical_function ?? undefined,
    note: e.technical_function ? undefined : "İşlevi kaynakta yok",
  }));

const nameOf = (d: WorkspaceData, id?: string | null) =>
  d.analysis?.snapshot.elements.find((e) => e.element_id === id)?.canonical_name ?? id ?? "";

export const plainLabel = (label: string) => label.replace(/\s*\(.*\)$/, "");

const claimItems = (d: WorkspaceData): Item[] =>
  (d.draft?.claims ?? []).map((c) => ({
    title: `İstem ${c.claim_number}, ${c.is_independent ? "bağımsız" : "bağımlı"}`,
    detail: c.assembled_text,
  }));

const sectionItems = (d: WorkspaceData): Item[] =>
  (d.specification?.sections ?? []).map((s) => ({
    title: SECTION_TITLE[s.section_key] ?? s.title,
    detail: s.content,
    tone: s.stale ? "wait" : undefined,
    note: s.stale ? "Değişiklikten etkilendi" : undefined,
  }));

const CONCLUSION: Record<string, string> = {
  independent_claim_feature: "Bağımsız istemde korunacak",
  dependent_claim_feature: "Bağımlı istemde korunacak",
  distinguishing_feature: "Ayırt edici özellik",
  prior_art_disclosed_feature: "Önceki teknikte var",
  technical_problem: "Teknik problem",
  technical_solution: "Teknik çözüm",
  technical_effect: "Teknik etki",
  protected_feature: "Korunacak özellik",
  expert_reasoning: "Uzman gerekçesi",
  prior_art_reference: "Önceki teknik belgesi",
  uncertainty: "Belirsizlik",
};
const conclusions = (f: FlowData): Item[] =>
  f.artifacts
    .filter((a) => a.artifact_type === "research_report_conclusions" && a.freshness === "current")
    .flatMap((a) => list<{ kind: string; text: string }>(a.payload.items))
    .map((c) => ({ title: CONCLUSION[c.kind] ?? "Rapor sonucu", detail: c.text }));

export const NODES: FlowNode[] = [
  {
    id: "source_registration",
    phase: "sources",
    label: "Belge yükleme",
    kind: "you",
    what: "Araştırma raporunu, soru-cevabı ve görselleri yüklersiniz.",
    how: "",
  },
  {
    id: "document_parsing",
    phase: "sources",
    label: "Metne çevirme",
    kind: "rule",
    what: "Belgeyi paragraflara ayırır ve her paragrafa bir kaynak kimliği verir.",
    how: "Word ve PDF dosyalarını Docling paragraf, numaralı liste, tablo ve şekillere ayırır; kurulu değilse yerleşik okuyucu çalışır. Dil modeli kullanılmaz; çizimin ne gösterdiğini sonraki adımda görsel model okur. Sonraki adımlardaki her bilgi bu paragraf kimliğine bağlanır.",
    input: ({ d }) =>
      newestSources(d).map((s) => ({ title: s.file_name, note: roleLabel(s.source_role) })),
    output: ({ d }) => paragraphs(d, () => true),
    nothing: "Belgelerde okunabilir metin bulunamadı.",
  },
  {
    id: "invention_analysis",
    phase: "analysis",
    label: "Buluşu anlama",
    kind: "model",
    what: "Buluşun problemini, çalışma prensibini ve ana parçalarını özetler.",
    how: "Rapordan yalnızca buluşu anlatan paragrafları alır. Arama anahtarları, başka patentlerin anlatımı ve buluşçuya sorulan sorular verilmez.",
    input: ({ d }) => aboutInvention(d),
    output: (f) => {
      const p = payloadOf(f, "invention_analysis");
      const parts = list<string>(p?.main_components);
      return [
        ...(parts.length ? [{ title: "Ana parçalar", detail: parts.join(", ") }] : []),
        ...list<{ kind: string; text: string }>(p?.statements).map((s) => ({
          title: STATEMENT_KIND[s.kind] ?? s.kind,
          detail: s.text,
        })),
      ];
    },
  },
  {
    id: "visual_analysis",
    phase: "analysis",
    label: "Şekil okuma",
    kind: "model",
    optional: true,
    what: "Teknik çizimdeki numaraları okur ve metinle karşılaştırır.",
    how: "Görsel, görüntü okuyabilen modele gönderilir. Şekilde olup metinde olmayan numaralar teknik incelemede gösterilir.",
    input: ({ d }) =>
      newestSources(d)
        .filter((s) => /\.(png|jpe?g)$/i.test(s.file_name))
        .map((s) => ({ title: s.file_name })),
    output: ({ d }) =>
      d.visuals.flatMap((v) => [
        ...v.observations.map((o) => ({
          title: [o.label, o.reference_number && `(${o.reference_number})`]
            .filter(Boolean)
            .join(" "),
          note: `Şekil ${v.figure_number}`,
        })),
        ...v.cross_modal_findings
          .filter((c) => c.kind !== "text_only_missing_in_figure")
          .map((c) => ({
            title: findingText(c.kind, c.description),
            tone: c.kind === "matched" ? ("ok" as const) : ("wait" as const),
          })),
      ]),
    nothing: "Şekilde okunabilen numara yok.",
  },
  {
    id: "technical_extraction",
    phase: "analysis",
    label: "Unsur çıkarımı",
    kind: "model",
    what: "Numaralı parçaları, işlevlerini ve aralarındaki bağlantıları çıkarır.",
    how: "Metin ve varsa çizimler birlikte okunur. Model her unsur için kaynaktan birebir alıntı verir, program alıntıyı belgede arar. Bulunmayan alıntının unsuru atılır.",
    input: ({ d }) => aboutInvention(d),
    output: ({ d }) => [
      ...elementItems(d, true),
      ...(d.analysis?.snapshot.propositions ?? []).map((p) => ({
        title: `Bağlantı: ${nameOf(d, p.subject_element_id)} → ${nameOf(d, p.target_element_id) || p.object_value}`,
        detail: p.predicate,
      })),
      ...(d.extraction.evidence_checks ?? [])
        .filter((c) => c.outcome === "rejected")
        .map((c) => ({
          title: `Atıldı: ${c.name}`,
          detail: c.note,
          note: "Alıntısı belgede yok",
          tone: "bad" as const,
        })),
      ...(d.extraction.excluded_candidates ?? []).map((c) => ({
        title: `Unsur sayılmadı: ${c.name}`,
        detail: c.reason,
      })),
    ],
    nothing: "Metinde unsur bulunamadı.",
  },
  {
    id: "reconciliation",
    phase: "analysis",
    label: "Çelişki kontrolü",
    kind: "rule",
    what: "Aynı numara, aynı ad ve çelişen bilgi var mı bakar.",
    how: "Belgelerden gelen unsurlar yan yana konur. Sistem çelişkiyi kendisi çözmez, teknik incelemede gösterir.",
    input: ({ d }) => elementItems(d, true),
    output: ({ d }) =>
      d.issues.map((i) => ({ title: questionText(i.description), tone: "wait" as const })),
    nothing: "Çelişki veya eksik işlev bulunmadı.",
  },
  {
    id: "missing_information",
    phase: "analysis",
    label: "Boşluk kontrolü",
    kind: "rule",
    what: "Belgelerde işlevi yazmayan unsurları işaretler.",
    how: "Boş kalan bilgi uydurulmaz ve buluşçuya soru sorulmaz; yanıtlar zaten soru-cevap belgesiyle gelir.",
    input: ({ d }) => elementItems(d, true),
    output: ({ d }) =>
      (d.analysis?.snapshot.elements ?? [])
        .filter((e) => !e.technical_function)
        .map((e) => ({ title: e.canonical_name, note: "İşlevi yazmıyor", tone: "wait" as const })),
    nothing: "Her unsurun işlevi belgelerde var.",
  },
  {
    id: "expert_technical_review",
    phase: "analysis",
    label: "Teknik analiz onayı",
    kind: "you",
    what: "Özeti, görselleri ve unsurları kontrol eder, analizi onaylarsınız.",
    how: "",
  },
  {
    id: "corporate_retrieval",
    phase: "terms",
    label: "Kurumsal arama",
    kind: "search",
    what: "Önce buluşa en yakın patentleri, sonra her unsur için benzer tanımları bulur.",
    how: "Unsur adıyla kelime araması (BM25) ve ad ile işlevle anlam araması ayrı sıralama üretir, RRF ikisini birleştirir. Benzer patentler, onayladığınız unsur listesi patentlerin unsur listeleriyle karşılaştırılarak bulunur. Benzer patentlerdeki aynı tür kayıtlardan en fazla ikisi öne alınır, gerisi bütün veritabanından gelir; isterseniz yalnızca seçtiğiniz patentlerde aranır. Buluşun kendi patenti aramadan gizlenir. Sağdaki etiket yalnızca ortak kelimelere bakar; kaydın doğru olup olmadığını söylemez, sıralamayı değiştirmez.",
    input: ({ d }) => elementItems(d),
    output: ({ d }) => [
      ...(d.runs[0]?.query_payload?.selected_patents ?? []).map((p) => ({
        title: `En yakın ${p.rank}. patent: ${p.title}`,
        note: p.file_name,
      })),
      ...(d.runs[0]?.query_payload?.excluded_patents ?? []).map((name) => ({
        title: `Gizlendi: ${name}`,
        note: "Buluşun kendisi",
      })),
      ...d.runs.map((r) => ({
        title: nameOf(d, r.element_id),
        detail: `${r.results.length} aday`,
        note: TERM_STATUS[r.query_payload?.term_status ?? "no_corporate_source"].label,
      })),
    ],
    nothing: "Kurumsal kayıt bulunamadı.",
  },
  {
    id: "element_suggestion",
    phase: "terms",
    label: "Ad önerisi",
    kind: "rule",
    what: "Arama sonuçlarından kullanılabilecek kurumsal adları önerir.",
    how: "Öneri otomatik uygulanmaz. Adı farklı olan kayıtlar da nedeniyle birlikte gösterilir.",
    input: ({ d }) =>
      d.runs.map((r) => ({
        title: nameOf(d, r.element_id),
        detail: r.results.map((x) => x.suggested_term).join(", "),
      })),
    output: (f) =>
      Object.entries(
        record<Array<{ suggested_name: string; contextual_suitability: string }>>(
          payloadOf(f, "element_suggestions")?.suggestions_by_element,
        ),
      ).map(([id, options]) => ({
        title: nameOf(f.d, id),
        detail: [...new Set(options.map((o) => o.suggested_name))].join(", "),
      })),
    nothing: "Önerilecek kurumsal ad yok.",
  },
  {
    id: "element_definition",
    phase: "terms",
    label: "Tanım yazma",
    kind: "model",
    what: "Her unsur için genel ve buluşa özgü tanımı ayrı yazar, sonra birleştirir.",
    how: "Genel bölüm yalnızca kurumun eski tanımlarını, özgü bölüm yalnızca bu buluşun belgelerini görür. Referans numaralarını model değil program yazar.",
    input: ({ d }) =>
      d.runs.map((r) => ({
        title: nameOf(d, r.element_id),
        detail: r.results[0]?.corporate_definition,
        note: r.results[0]?.source_file_name,
      })),
    output: ({ d }) =>
      Object.values(d.definitions).flatMap((x) => [
        {
          title: `${x.canonical_term}: genel tanım`,
          detail: x.general_concept_definition ?? undefined,
          note: x.general_concept_definition
            ? undefined
            : (x.general?.note ?? "Üretilmedi; dil modeli gerekir"),
          tone: x.general_concept_definition ? undefined : ("wait" as const),
        },
        {
          title: `${x.canonical_term}: buluşa özgü tanım`,
          detail: x.case_specific_definition ?? undefined,
          note: x.case?.note ?? undefined,
        },
        ...(x.proposed_definition
          ? [{ title: `${x.canonical_term}: önerilen tanım`, detail: x.proposed_definition }]
          : []),
      ]),
  },
  {
    id: "terminology_review",
    phase: "terms",
    label: "Terim onayı",
    kind: "you",
    what: "Her unsurun kullanılacak adını ve tanımını onaylarsınız.",
    how: "",
  },
  {
    id: "prior_art_analysis",
    phase: "claims",
    label: "Önceki teknikle karşılaştırma",
    kind: "rule",
    optional: true,
    what: "Buluşun özelliklerini D1, D2 gibi belgelerle tek tek karşılaştırır.",
    how: "Her özellik için benzer, farklı veya belirsiz der. Yenilik kararı vermez.",
    input: ({ d }) => [
      ...elementItems(d),
      ...paragraphs(d, (role) => role === "prior_art_reference").map((p) => ({
        ...p,
        tone: "wait" as const,
      })),
    ],
    output: ({ d }) =>
      d.priorArt.flatMap((p) =>
        p.comparison_matrix.map((r) => ({
          title: r.invention_feature,
          note: `${p.reference_doc_label}: ${{ different: "farklı", similar: "benzer", uncertain: "belirsiz" }[r.comparison_status] ?? "karşılığı bulunamadı"}`,
        })),
      ),
    nothing: "Önceki teknik belgesi yüklenmedi.",
  },
  {
    id: "protection_strategy",
    phase: "claims",
    label: "İstem planı",
    kind: "model",
    what: "İlk istemde hangi parçaların birlikte korunacağını ve bağımlı istemlerin ne ekleyeceğini planlar.",
    how: "Model belgelerin tamamını ve onaylı tanımları okur. Program planı denetler: yalnızca onaylı unsurlar, kaynağı gösterilen özellikler, doğru sıra ve kardeş seçenekler.",
    input: (f) => [...conclusions(f), ...elementItems(f.d)],
    output: ({ d }) =>
      d.strategies.map((s) => ({
        title: plainLabel(s.label),
        detail: s.targets.map((t) => t.title).join("; "),
        note: `${s.targets.length} istem`,
      })),
  },
  {
    id: "protection_strategy_review",
    phase: "claims",
    label: "Strateji onayı",
    kind: "you",
    what: "İstem planını inceler, gerekirse düzelttirir ve onaylarsınız.",
    how: "",
  },
  {
    id: "claim_generation",
    phase: "claims",
    label: "İstem yazımı",
    kind: "model",
    what: "Onayladığınız plandaki her istemi kurumun istem diliyle yazar.",
    how: "Plana uymayan, tanıtılmamış unsur ya da belgede olmayan sayı içeren metin bir kez geri gönderilir; yine uymazsa onaylı tanımlardan kurulan metin kullanılır.",
    input: ({ d }) =>
      (d.strategies[0]?.targets ?? []).map((t) => ({
        title: t.title,
        note: t.element_ids.map((e) => nameOf(d, e)).join(", "),
      })),
    output: ({ d }) =>
      (d.draft?.claims ?? []).flatMap((c) =>
        c.modules.map((m) => ({
          title: `İstem ${c.claim_number}`,
          detail: m.text,
          note: `Dayandığı unsur: ${m.element_ids.map((e) => nameOf(d, e)).join(", ")}`,
        })),
      ),
  },
  {
    id: "claim_assembly",
    phase: "claims",
    label: "İstem kurma",
    kind: "rule",
    what: "İfadeleri istem diliyle birleştirir, numara ve bağımlılıkları verir.",
    how: "Hukuki kalıp ve numaralar koddan gelir. Dil modeli istemin yapısını değiştiremez.",
    input: ({ d }) =>
      (d.draft?.claims ?? []).flatMap((c) =>
        c.modules.map((m) => ({ title: `İstem ${c.claim_number}`, detail: m.text })),
      ),
    output: ({ d }) => claimItems(d),
  },
  {
    id: "claim_paraphrase",
    phase: "claims",
    label: "Alternatif ifadeler",
    kind: "model",
    optional: true,
    what: "Aynı anlamda başka yazılışlar önerir.",
    how: "Kapsamı değiştiren veya yeni özellik ekleyen öneriler elenir. Hangisinin kullanılacağını siz seçersiniz.",
    input: ({ d }) => claimItems(d),
    output: ({ d }) =>
      d.expressions.flatMap((m) =>
        m.options.map((o) => ({
          title: `İstem ${m.claim_number}`,
          detail: o.text,
          note: o.text === m.current_text ? "Şu an kullanılan" : undefined,
        })),
      ),
  },
  {
    id: "deterministic_claim_validation",
    phase: "claims",
    label: "Kural denetimi",
    kind: "rule",
    what: "Kaynaksız özellik, yanlış numara ve onaysız terim arar.",
    how: "Yirmi altı sabit kural uygulanır. Bir hata varsa istemler onaylanamaz.",
    input: ({ d }) => claimItems(d),
    output: ({ d }) =>
      (d.draft?.validation_summary.issues ?? []).map((i) => ({
        title: issueText(i.rule_id, i.message),
        tone: i.severity === "error" ? "bad" : "wait",
      })),
    nothing: "Bütün kurallar geçti.",
  },
  {
    id: "claim_critic",
    phase: "claims",
    label: "Denetçi yorumu",
    kind: "model",
    what: "İstemleri eleştirel gözle okuyup uyarı yazar.",
    how: "Denetçi yalnızca uyarır; istemi değiştiremez veya reddedemez.",
    input: ({ d }) => claimItems(d),
    output: ({ d }) =>
      (d.draft?.critic_summary?.suggestions ?? []).map((s) => ({
        title: CRITIC_CATEGORY[s.category] ?? s.category,
        detail: s.suggestion,
      })),
    nothing: "Denetçinin uyarısı yok.",
  },
  {
    id: "claims_review",
    phase: "claims",
    label: "İstem onayı",
    kind: "you",
    what: "İstemleri düzenler ve onaylarsınız.",
    how: "",
  },
  {
    id: "specification_generation",
    phase: "specification",
    label: "Tarifname yazımı",
    kind: "model",
    what: "Tarifnamenin bütün bölümlerini kurumun başvuru düzeninde yazar.",
    how: "Model belgelerin tamamını ve çizimleri görür, her istem için ayrı açıklama yazar. Kaynağı gösterilmeyen paragraf ve belgede olmayan sayı metne alınmaz. İstemleri, referans numaralarını ve şekil numaralarını program koyar. Sizin düzelttiğiniz bölümler korunur.",
    input: ({ d }) => [...claimItems(d), ...elementItems(d)],
    output: ({ d }) => sectionItems(d),
  },
  {
    id: "specification_paraphrase",
    phase: "specification",
    label: "Tarifname alternatifleri",
    kind: "model",
    optional: true,
    what: "Bölümler için başka yazılışlar önerir.",
    how: "Yalnızca istem onayında “Alternatif ifadeler de öner” seçilirse çalışır.",
    input: ({ d }) => sectionItems(d),
    output: (f) =>
      list<{ artifact_id: string; proposed_text: string }>(
        payloadOf(f, "specification_paraphrases")?.proposals,
      ).map((p) => ({
        title: SECTION_TITLE[p.artifact_id] ?? p.artifact_id,
        detail: p.proposed_text,
      })),
    nothing: "Alternatif istenmedi veya kapsamı koruyan bir alternatif bulunamadı.",
  },
  {
    id: "specification_validation",
    phase: "specification",
    label: "Bölüm denetimi",
    kind: "rule",
    what: "Bölümler arasında terim, numara ve istem uyumunu denetler.",
    how: "Sabit kurallar uygulanır. Sorun varsa tarifname bir kez yeniden yazılır, düzelmezse size sorulur.",
    input: ({ d }) => sectionItems(d),
    output: ({ d }) =>
      (d.specification?.validation_summary.issues ?? []).map((i) => ({
        title: issueText(i.rule_id, i.message),
        detail: i.section_key ? SECTION_TITLE[i.section_key] : undefined,
        tone: i.severity === "warning" ? ("wait" as const) : ("bad" as const),
      })),
    nothing: "Bölümler birbiriyle uyumlu.",
  },
  {
    id: "final_consistency_review",
    phase: "specification",
    label: "Son tutarlılık",
    kind: "rule",
    what: "Bütün parçaların aynı sürüme ait olduğunu doğrular.",
    how: "Bir unsur sonradan değiştiyse eski istem veya tarifname onaya gidemez.",
    input: ({ d }) => [...claimItems(d), ...sectionItems(d).map((s) => ({ title: s.title }))],
    output: ({ d }) => [
      { title: "Teknik analiz", note: `sürüm ${d.analysis?.version_number ?? "-"}` },
      { title: "İstemler", note: `sürüm ${d.draft?.version_number ?? "-"}` },
      { title: "Tarifname", note: `sürüm ${d.specification?.version_number ?? "-"}` },
      ...d.metrics.term_violations.map((v) => ({ title: v, tone: "bad" as const })),
    ],
  },
  {
    id: "final_expert_review",
    phase: "specification",
    label: "Son onay ve Word",
    kind: "you",
    what: "Tarifnameyi onaylar ve indirirsiniz.",
    how: "",
  },
];

export const PHASES = STEPS.map((s) => ({ ...s, nodes: NODES.filter((n) => n.phase === s.id) }));

/** Position in the whole workflow, 1 to 26. */
export const stepNumber = (id: string) =>
  String(NODES.findIndex((n) => n.id === id) + 1).padStart(2, "0");

export type NodeStatus = "done" | "turn" | "partial" | "stale" | "skipped" | "failed" | "later";
export const STATUS_LABEL: Record<NodeStatus, string> = {
  done: "tamam",
  turn: "sıra sizde",
  partial: "eksik",
  stale: "yenilenmeli",
  skipped: "çalışmadı",
  failed: "hata",
  later: "sırası gelmedi",
};

/** Which records of a run belong to a step; calls made outside the graph have no node name. */
const CALL_OWNER: Array<[RegExp, string]> = [
  [/ sources/, "document_parsing"],
  [/ visual-analyses/, "visual_analysis"],
  [/ extract/, "technical_extraction"],
  [/ retrieval/, "corporate_retrieval"],
  [/ strategy\/assemble/, "claim_generation"],
  [/ claims\//, "claim_critic"],
  [/ specification/, "specification_generation"],
];
export const callNode = (run: RunRecord, call: LlmCall) =>
  call.node ?? CALL_OWNER.find(([pattern]) => pattern.test(run.action))?.[1] ?? null;

/** The newest run in which this step did something. */
export function lastRun(runs: RunRecord[], id: string) {
  for (const run of runs) {
    const node = run.nodes.find((n) => n.stage === id);
    const calls = run.llm_calls.filter((c) => callNode(run, c) === id);
    if (node || calls.length) return { run, node, calls };
  }
  return null;
}

export function nodeStatuses(f: FlowData, runs: RunRecord[]): Record<string, NodeStatus> {
  const { d } = f;
  const phase = stepStates(d);
  const strategyChosen = Boolean(d.draft);
  const finished: Record<string, boolean> = {
    // Uploading ends when the expert has the documents examined.
    source_registration: Boolean(d.analysis),
    expert_technical_review: phase.analysis === "done",
    terminology_review: phase.terms === "done",
    protection_strategy_review: phase.terms === "done" && draftIsCurrent(d),
    claims_review: phase.claims === "done",
    final_expert_review: phase.specification === "done",
  };
  const ran: Record<StepId, boolean> = {
    sources: d.sources.length > 0,
    analysis: Boolean(d.analysis),
    terms: phase.analysis === "done" && d.runs.length > 0,
    claims: phase.terms === "done" && draftIsCurrent(d),
    specification: phase.claims === "done" && specificationIsCurrent(d),
  };
  const beforeStrategy = ["prior_art_analysis", "protection_strategy"];
  const statuses: Record<string, NodeStatus> = {};
  let turnGiven = false;
  for (const node of NODES) {
    let status: NodeStatus;
    if (node.kind === "you") {
      status = finished[node.id] ? "done" : turnGiven ? "later" : "turn";
      if (status === "turn") turnGiven = true;
      // The way back in: everything before this point is waiting for the expert's word.
      if (status === "later" && phase[node.phase] === "stale") status = "stale";
    } else {
      const reached = beforeStrategy.includes(node.id) ? phase.terms === "done" : ran[node.phase];
      const problem = lastRun(runs, node.id)?.node?.status;
      const empty = !(node.output?.(f).length ?? 0);
      const outdated = phase[node.phase] === "stale" && (strategyChosen || node.phase === "terms");
      status = reached
        ? problem === "failed" || problem === "error"
          ? "failed"
          : node.id === "element_definition" && definitionsMissing(d).length
            ? "partial"
            : node.optional && empty
              ? "skipped"
              : "done"
        : outdated
          ? "stale"
          : "later";
    }
    statuses[node.id] = status;
  }
  return statuses;
}

/** The expert's next job, in words for the button that leads there. */
export function nextJob(d: WorkspaceData): string {
  if (!d.sources.length) return "Belge yükleyin";
  if (!d.analysis) return "Belgeleri inceletin";
  if (d.analysis.status !== "approved") return "Teknik analizi onaylayın";
  const pending = termsPending(d).length;
  if (pending) return `${pending} terimi onaylayın`;
  if (!draftIsCurrent(d)) return "Koruma stratejisini seçin";
  if (d.draft?.status !== "approved") return "İstemleri okuyup onaylayın";
  if (!specificationIsCurrent(d)) return "Tarifnameyi yazdırın";
  return "Tarifnameyi onaylayın";
}
