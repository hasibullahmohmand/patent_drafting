/** Everything the server names in code, said the way a patent expert would. */

import {
  ApiError,
  type DocumentRole,
  type ElementRecord,
  type Evidence,
  type TermStatus,
} from "@/lib/api";

export const DOCUMENT_ROLES: Array<{ value: DocumentRole; label: string; hint: string }> = [
  {
    value: "invention_disclosure",
    label: "Buluş bildirim formu",
    hint: "Buluşun kendisini anlatan belge",
  },
  { value: "technical_drawing", label: "Teknik çizim", hint: "Numaralı şekil veya fotoğraf" },
  { value: "inventor_qa", label: "Buluşçu soru-cevap", hint: "Buluşçunun verdiği yanıtlar" },
  { value: "expert_statement", label: "Uzman beyanı", hint: "Uzmanın eklediği teknik açıklama" },
  {
    value: "research_report",
    label: "Araştırma raporu",
    hint: "Uzmanın koruma ve fark değerlendirmesi",
  },
  {
    value: "prior_art_reference",
    label: "Önceki teknik (D1, D2)",
    hint: "Buluşa ait olmayan eski çözüm",
  },
  {
    value: "reference_specification",
    label: "Referans tarifname",
    hint: "Yalnızca biçim ve üslup örneği",
  },
];

export const roleLabel = (role?: string | null) =>
  DOCUMENT_ROLES.find((r) => r.value === role)?.label ?? "Rolü belirsiz";

const INSIDE = /^(?:docx|pdf)_fig_(\d+)/;
/** A picture taken out of a Word or PDF file; its stored name is only technical. */
export const isInside = (name: string) => INSIDE.test(name);
export const fileLabel = (name: string) => {
  const number = INSIDE.exec(name)?.[1];
  return number ? `Belgedeki ${number}. görsel` : name;
};

export const PARSE_STATUS: Record<string, { label: string; tone: "ok" | "wait" | "bad" }> = {
  parsed: { label: "Metin okundu", tone: "ok" },
  visual_registered_only: { label: "Görsel kaydedildi", tone: "ok" },
  cad_parsed_metadata: { label: "CAD bilgisi okundu", tone: "ok" },
  partial_ocr_required: { label: "Bazı sayfalar okunamadı", tone: "wait" },
  ocr_required: { label: "Taranmış belge, metin okunamadı", tone: "bad" },
  cad_conversion_required: { label: "CAD dosyası dönüştürülmeli", tone: "bad" },
  unsupported: { label: "Bu dosya türü okunamıyor", tone: "bad" },
};

export const TERM_STATUS: Record<TermStatus, { label: string; tone: "ok" | "wait" | "bad" }> = {
  corporate_exact: { label: "Kurumda aynı adla var", tone: "ok" },
  corporate_suggested: { label: "Kurumda benzeri var", tone: "ok" },
  corporate_name_only: { label: "Adı aynı, işlevini karşılaştırın", tone: "wait" },
  no_corporate_source: { label: "Kurumda karşılığı yok", tone: "bad" },
};

/** The label compares words only, so it never says that a record is right or wrong. */
export const VERDICT: Record<string, { label: string; tone?: "ok" | "wait" | "bad" }> = {
  suitable: { label: "İfadesi çok benzer", tone: "ok" },
  partially_suitable: { label: "İfadesi benzer", tone: "ok" },
  needs_expert_review: { label: "İşlevini karşılaştırın", tone: "wait" },
  unsuitable: { label: "Adı farklı" },
};

/** Nothing of the same kind was found; the rows only show how the corporation words things. */
export const NO_SAME_KIND =
  "Kurumda bu unsurla aynı tür bir kayıt bulunamadı. Aşağıdakiler yalnızca en yakın ifadelerdir; bu bir hata değildir.";
export const onlyOtherKinds = (results: Array<{ suitability_verdict: string }>) =>
  results.length > 0 && results.every((r) => r.suitability_verdict === "unsuitable");

const RATIONALE: Array<[string, string]> = [
  ["Element name matches", "Adı aynı; işlevini karşılaştırın."],
  ["Technical overlap detected", "İşlev örtüşüyor; tanımda eski patente özgü bir sınırlama var."],
  ["Strong multi-axis", "İşlev ve bağlam kelimeleri bu buluşla örtüşüyor."],
  ["Same kind of part", "Aynı tür parça, ortak kelimesi az."],
  ["Partial technical overlap", "Ortak kelimeleri var; işlev ve yapıyı karşılaştırın."],
  ["Low technical overlap", "Başka bir parça; bu buluşla ortak kelimesi az."],
  ["Insufficient verified", "Bu unsurun işlevi eksik olduğu için karşılaştırılamadı."],
];
export const rationaleText = (text: string) =>
  RATIONALE.find(([start]) => text.startsWith(start))?.[1] ?? text;

export const COMPARISON: Record<string, { label: string; tone: "ok" | "wait" | "bad" }> = {
  different: { label: "Farklı", tone: "ok" },
  similar: { label: "Benzer", tone: "bad" },
  uncertain: { label: "Belirsiz", tone: "wait" },
  unproven: { label: "Karşılığı bulunamadı", tone: "wait" },
};

const PROPERTY_NAME: Record<string, string> = {
  material: "malzeme",
  function: "işlev",
  measured_quantity: "ölçülen büyüklük",
  operating_range: "çalışma aralığı",
  mounting: "montaj yeri",
  output_signal: "çıkış sinyali",
  geometry: "geometri",
  position: "konum",
  connections: "bağlantılar",
  input_signal: "giriş sinyali",
  decision_logic: "karar mantığı",
  controlled_element: "kumanda ettiği unsur",
  output_action: "ürettiği kumanda",
  input_data: "girdi verisi",
  processing_logic: "işleme mantığı",
  output_data: "çıktı verisi",
  operating_condition: "çalışma koşulu",
  precondition: "ön koşul",
  action: "işlem",
  result: "sonuç",
};
export const propertyName = (name: string) => PROPERTY_NAME[name] ?? name.replaceAll("_", " ");

export function questionText(text: string): string {
  const missing = /^'([^']+)' \([^)]*\).*belirtilmemiş: ([^.]+)\./.exec(text);
  if (missing) {
    const wanted = missing[2].split(",").map((n) => propertyName(n.trim()));
    return `${missing[1]} için şu bilgiler kaynaklarda yok: ${wanted.join(", ")}.`;
  }
  return text
    .replace(
      /Element '([^']+)' lacks a verified technical function\./,
      "“$1” unsurunun işlevi kaynaklarda yok.",
    )
    .replace(
      /Multiple element candidates share canonical name '([^']+)'\./,
      "“$1” adı birden fazla unsurda kullanılmış.",
    )
    .replace(
      /Reference number '([^']+)' is assigned to multiple elements\./,
      "$1 numarası birden fazla unsura verilmiş.",
    )
    .replace(
      /Conflicting propositions for .*? under identical condition\./,
      "Kaynaklar aynı koşul için farklı bilgi veriyor.",
    )
    .replace(/ \((?:el-[^)]+|E\d+)\)/g, "")
    .replace(/'([^']+)'/g, "“$1”");
}

export const limitationText = (text: string) => {
  const marker = /restrictive marker '([^']+)'/.exec(text)?.[1];
  return marker ? `“${marker}” ifadesi` : text;
};

export const approverName = (id: string) => (id === "local-expert" ? "Yerel uzman" : id);

export const STATEMENT_KIND: Record<string, string> = {
  technical_problem: "Teknik problem",
  technical_effect: "Teknik etki",
  operating_principle: "Çalışma prensibi",
  process_step: "Süreç adımı",
  alternative_embodiment: "Alternatif uygulama",
  technical_function: "Teknik işlev",
};

export const SECTION_TITLE: Record<string, string> = {
  title: "Buluş başlığı",
  technical_field: "Teknik alan",
  background: "Tekniğin bilinen durumu",
  technical_problem_and_objective: "Teknik problem ve amaç",
  summary_of_invention: "Buluşun özeti",
  brief_description_of_drawings: "Şekillerin açıklaması",
  reference_numerals: "Referans numaraları",
  detailed_description: "Ayrıntılı açıklama",
  operating_principle: "Çalışma prensibi",
  embodiments_and_alternatives: "Uygulama biçimleri",
  claims: "İstemler",
  abstract: "Özet",
};

const FINDING_KIND: Record<string, string> = {
  matched: "Metinle eşleşti",
  visual_only_unmentioned_in_text: "Yalnızca şekilde görüldü",
  text_only_missing_in_figure: "Metinde var, şekilde yok",
  reference_mismatch: "Referans numarası uyuşmuyor",
  uncertain_localization: "Yeri belirsiz",
};
export const findingText = (kind: string, description: string) => {
  const name = /'([^']+)'/.exec(description)?.[1];
  const ref = /ref(?:=| \()(\w+)/.exec(description)?.[1];
  const label = FINDING_KIND[kind] ?? kind;
  return name
    ? `${label}: ${name}${ref && ref !== "none" ? ` (${ref})` : ""}`
    : `${label}: ${description}`;
};

const RULE: Record<string, string> = {
  PROJECT_KEY_MISMATCH: "İstem taslağı bu projeye ait değil.",
  STALE_ANALYSIS_VERSION: "Taslak eski bir teknik analize göre yazılmış.",
  UNAPPROVED_PROTECTION_STRATEGY: "Koruma stratejisi henüz onaylanmamış.",
  STALE_STRATEGY_VERSION: "Taslak eski bir koruma stratejisine göre yazılmış.",
  STALE_DOWNSTREAM_OUTPUTS: "Taslağın dayandığı bilgilerden bazıları değişti.",
  UNAPPROVED_KNOWLEDGE_SNAPSHOT: "Teknik analiz henüz onaylanmamış.",
  CLAIM_NUMBERING_NON_SEQUENTIAL: "İstem numaraları sıralı değil.",
  MODULE_TEXT_DRIFT: "İstem metni, onaylı parçalarıyla aynı değil.",
  UNSUPPORTED_CLAIM_TEXT: "İstemde onaylı parçaların dışında metin var.",
  METHOD_CLAIM_WITHOUT_STEPS: "Yöntem istemi doğrulanmış işlem adımı içermiyor.",
  UNKNOWN_PROCESS_STEP: "İşlem adımı onaylı analizde yok.",
  UNGROUNDED_CLAIM_MODULE: "Bu ifade hiçbir unsura bağlı değil.",
  UNSUPPORTED_NUMERIC_VALUE_OR_UNIT: "Analizde olmayan bir sayı veya birim kullanılmış",
  NEGATED_FACT_MISUSE: "Kaynakta olumsuz geçen bilgi olumlu yazılmış.",
  UNKNOWN_ELEMENT_REFERENCE: "İstem, analizde olmayan bir unsura dayanıyor.",
  INELIGIBLE_TECHNICAL_ELEMENT: "İstem, onaylanmamış bir unsura dayanıyor.",
  UNKNOWN_PROPOSITION_REFERENCE: "İstem, analizde olmayan bir bağlantıya dayanıyor.",
  INELIGIBLE_TECHNICAL_PROPOSITION: "İstem, onaylanmamış bir bağlantıya dayanıyor.",
  INVALID_DEPENDENCY_PATH: "Bağımlı istemin bağlandığı istem geçersiz.",
  WORDING_NOT_IN_SOURCES: "Kaynaklarda geçmeyen sözcükler, anlamını kontrol edin",
  ELEMENT_NOT_INTRODUCED: "Üstteki istemlerde tanıtılmadan kullanılan unsur",
  ALTERNATIVES_CHAINED: "Bir seçenek, aynı işin başka bir seçeneğine bağlanmış.",
  DUPLICATE_CLAIM: "Bu istem başka bir istemle aynı şeyi söylüyor.",
  SPEC_PROJECT_MISMATCH: "Tarifname bu projeye ait değil.",
  SPEC_STALE_ANALYSIS_VERSION: "Tarifname eski bir teknik analize göre yazılmış.",
  SPEC_STALE_CLAIM_VERSION: "Tarifname eski istemlere göre yazılmış.",
  SPEC_UNAPPROVED_CLAIM_DRAFT: "İstemler henüz onaylı değil.",
  MISSING_REQUIRED_SECTION: "Bu bölüm boş.",
  STALE_SPECIFICATION_SECTION: "Bazı bölümler değişiklikten etkilendi; tarifnameyi yenileyin.",
  SPEC_CLAIMS_SECTION_DRIFT: "İstemler bölümü onaylı istemlerle aynı değil.",
  ABSTRACT_WORD_LIMIT_EXCEEDED: "Özet kelime sınırını aşıyor.",
  SPEC_UNSUPPORTED_TECHNICAL_FEATURE: "Belgelerde geçmeyen sözcükler, anlamını kontrol edin",
  SPEC_UNSUPPORTED_NUMERIC_VALUE_OR_UNIT: "Belgelerde olmayan sayı veya birim",
  SPEC_FUNCTION_NEGATION_CONFLICT: "Belgelerde olmayan olumsuz bir ifade var.",
  SPEC_INVALID_REFERENCE_NUMERAL: "Referans numarası listesi onaylı unsurlarla uyuşmuyor.",
  CLAIM_NOT_SUPPORTED_BY_SPECIFICATION: "İstemdeki bir unsur tarifnamede açıklanmamış.",
  SPEC_ELEMENT_WITHOUT_NUMERAL: "İstemlerde geçen ama referans numarası olmayan unsurlar",
};
export function issueText(ruleId: string, message: string): string {
  const list = /\[([^\]]+)\]/.exec(message)?.[1]?.replaceAll("'", "");
  if (ruleId === "UNSUPPORTED_MODULE_TECHNICAL_FEATURE")
    return `Teknik analizde olmayan özellik: ${list ?? "belirtilmemiş"}. Önce teknik incelemede ekleyip onaylayın.`;
  if (ruleId === "TERMINOLOGY_INCONSISTENCY")
    return `Onaylı terim istemde geçmiyor: ${/'([^']+)'/.exec(message)?.[1] ?? ""}`;
  const text = RULE[ruleId];
  if (!text) return message;
  // A text without a full stop is completed by the words that the rule found.
  return text.endsWith(".") ? text : `${text}${list ? `: ${list}` : ""}.`;
}

export const CRITIC_CATEGORY: Record<string, string> = {
  semantic_drift: "Anlam kayması",
  unsupported_feature: "Desteklenmeyen özellik",
  ambiguity: "Belirsiz ifade",
  terminology_mismatch: "Terim uyumu",
  strategy_alignment: "Strateji uyumu",
};

const OUTCOME: Record<string, string> = {
  rejected: "Atıldı, alıntısı belgede yok",
  relocated: "Alıntı başka paragrafta bulundu, kaynak düzeltildi",
  no_quote: "Alıntı verilmedi, kaynağı siz kontrol edin",
};
export const outcomeText = (outcome: string) => OUTCOME[outcome];

const METHOD: Array<[RegExp, string]> = [
  [/qwen3/, "Anlam ve kelime araması (Qwen3)"],
  [/bge/, "Anlam ve kelime araması (BGE-M3)"],
  [/hybrid/, "Anlam ve kelime araması"],
  [/bm25/, "Yalnızca kelime araması"],
  [/memory/, "Yalnızca kurumsal hafıza"],
];
export const methodText = (method: string) =>
  METHOD.find(([pattern]) => pattern.test(method))?.[1] ?? method;

const ERRORS: Array<[RegExp, string]> = [
  [
    /Approve the terminology of these elements.*?: (.+)/,
    "Önce şu unsurların terimini onaylayın: $1.",
  ],
  [/already exists/, "Bu anahtarla bir proje zaten var. Başka bir anahtar yazın."],
  [
    /No parsed invention source/,
    "Buluşu anlatan okunabilir bir belge yok. Buluş bildirim formu veya teknik çizim ekleyin.",
  ],
  [/Approved technical analysis is required/, "Önce teknik analizi onaylayın."],
  [
    /definition_revision_reason/,
    "Tanım, onayladığınızdan farklı. Kurumsal hafızaya eklemek için değişikliğin gerekçesini yazın.",
  ],
  [/terminology is not currently approved/, "Bu terim henüz onaylı değil."],
  [/older analysis version/, "Teknik analiz değişti; istemleri yeniden oluşturun."],
  [/outdated analysis version/, "Teknik analiz değişti; istem ve tarifname yenilenmeli."],
  [
    /older protection strategy|outdated protection strategy/,
    "Koruma stratejisi değişti; istemleri yeniden oluşturun.",
  ],
  [/older claim draft|outdated claim draft/, "İstemler değişti; tarifnameyi yenileyin."],
  [/[Ss]tale claim draft/, "İstem taslağı güncel değil. Yeniden oluşturup onaylayın."],
  [/[Ss]tale specification/, "Tarifname güncel değil. Yenileyip onaylayın."],
  [
    /stale or outdated prior-art/,
    "Karşılaştırma eski analize göre yapılmış. Yeniden karşılaştırın.",
  ],
  [/bound claim draft/, "Önce istemleri onaylayın."],
  [
    /changed concurrently|changed while|changed during/,
    "Bu sırada bilgi değişti. İşlemi yeniden deneyin.",
  ],
  [
    /corpus .* not available|not available in PostgreSQL/,
    "Kurumsal arama verisi bulunamadı. Veritabanındaki kurumsal kayıtları kontrol edin.",
  ],
  [/no extractable (text )?spans/, "Belgede okunabilir metin yok."],
  [
    /Embedding coverage|Dense embeddings exist|no persisted corpus/,
    "Kurumsal arama modeli hazır değil. Sunucu kaydındaki model ayarını kontrol edin.",
  ],
  [/classification|not permitted|restricted/i, "Gizlilik ayarı bu işleme izin vermiyor."],
];
export function errorText(error: unknown): string {
  if (error instanceof TypeError)
    return "Sunucuya ulaşılamadı. Uygulamanın çalıştığını kontrol edip yeniden deneyin.";
  const message = error instanceof Error ? error.message : String(error);
  const issues = [...message.matchAll(/([A-Z_]{8,}) \(([^)]*(?:\[[^\]]*\][^)]*)?)\)/g)];
  if (issues.length > 0) return issues.map((m) => issueText(m[1], m[2])).join(" ");
  for (const [pattern, text] of ERRORS) {
    const found = pattern.exec(message);
    if (found) return text.replace("$1", found[1] ?? "");
  }
  return error instanceof ApiError ? `İşlem tamamlanamadı: ${message}` : message;
}

/** Where the workflow stopped, when it is not one of the four expert gates. */
export function pauseText(stage: string, note: string | undefined): string | null {
  if (stage === "corporate_retrieval")
    return `Kurumsal arama yapılamadı. ${errorText(new Error(note ?? ""))}`;
  if (stage === "claim_critic") return "İstem denetçisinin notları kararınızı bekliyor.";
  if (stage === "visual_analysis")
    return "Çizimler incelenemedi: görsel model şu an kullanılamıyor.";
  if (stage === "deterministic_claim_validation")
    return "Yazdığınız istem ifadesinin düzeltilmesi gerekiyor.";
  if (stage === "specification_validation") return "Tarifnamede düzeltilmesi gereken yerler var.";
  if (
    [
      "source_registration",
      "document_parsing",
      "invention_analysis",
      "technical_extraction",
    ].includes(stage)
  )
    return "Buluşu anlatan okunabilir bir belge gerekiyor.";
  return null;
}

/** Turn dependency keys into the few things an expert would recognise. */
export function staleSummary(keys: string[], elements: ElementRecord[]): string[] {
  const names = new Set<string>();
  const sections = new Set<string>();
  let strategy = false;
  let claims = false;
  for (const key of keys) {
    const [kind, ...rest] = key.split(":");
    const id = rest.at(-1) ?? "";
    if (kind === "term" || kind === "query")
      names.add(elements.find((e) => e.element_id === id)?.canonical_name ?? id);
    else if (kind === "strategy" || kind === "target") strategy = true;
    else if (kind === "claim" || kind === "claim_draft" || kind === "module") claims = true;
    else if (kind === "section") sections.add(SECTION_TITLE[id] ?? id);
  }
  return [
    ...(names.size ? [`Terim: ${[...names].join(", ")}`] : []),
    ...(strategy ? ["Koruma stratejisi"] : []),
    ...(claims ? ["İstemler"] : []),
    ...(sections.size ? [`Tarifname: ${[...sections].join(", ")}`] : []),
  ];
}

export function evidencePlace(evidence: Evidence, fileOf: (sourceId: string) => string): string {
  const ref = evidence.source_reference;
  const place = [
    ref.page_number ? `s. ${ref.page_number}` : null,
    ref.figure_number ? `Şekil ${ref.figure_number}` : null,
    ref.paragraph_number ? `paragraf ${ref.paragraph_number}` : null,
  ].filter(Boolean);
  return [fileOf(ref.source_id), ...place].join(", ");
}

export const corporateSource = (file: string, row?: number | null) => {
  const memory = /^corporate_memory_promotion:v(\d+)/.exec(file);
  if (memory) return `Kurumsal hafıza, sürüm ${memory[1]}`;
  return row ? `${file}, satır ${row}` : file;
};
