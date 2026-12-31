/** Runs the whole project on the sample invention and compares what happens with what must. */

import {
  ApiError,
  advanceWorkflow,
  approveFinalDraft,
  approveSpecification,
  assembleClaims,
  createProject,
  editClaimModule,
  fetchExport,
  getAnalysis,
  getClaims,
  getRetrievalAndTerminology,
  getSpecification,
  getStrategyAlternatives,
  listSources,
  reviewAnalysis,
  reviewTerminology,
  runCorporateRetrieval,
  uploadSource,
  watchExchanges,
  type ElementRecord,
  type Exchange,
} from "@/lib/api";
import { SAMPLE_TITLE, sampleFiles } from "./sample";

export interface Check {
  id: string;
  /** Step of the flow that this check is about, for the link to it. */
  node: string;
  name: string;
  why: string;
}
export interface Result {
  ok: boolean;
  seen: string;
}

export const CHECKS: Check[] = [
  {
    id: "read",
    node: "document_parsing",
    name: "Belgeler okunuyor",
    why: "Üç metin belgesinin de paragrafları çıkmalı.",
  },
  {
    id: "elements",
    node: "technical_extraction",
    name: "Unsurlar numaralarıyla bulunuyor",
    why: "Sensör 12, kontrolör 20 ve valf 30 çıkmalı.",
  },
  {
    id: "evidence",
    node: "technical_extraction",
    name: "Her unsurun kaynağı var",
    why: "Kaynağı olmayan unsur uydurulmuş olabilir.",
  },
  {
    id: "leak",
    node: "technical_extraction",
    name: "Önceki teknik buluşa karışmıyor",
    why: "D1 belgesindeki kompresör buluşun unsuru olmamalı.",
  },
  {
    id: "summary",
    node: "invention_analysis",
    name: "Buluşun özeti saklanıyor",
    why: "Özet arama ve istem yazımında kullanılacak; analizle birlikte kaydedilmeli.",
  },
  {
    id: "gate-analysis",
    node: "expert_technical_review",
    name: "Onaysız analizle arama yapılamıyor",
    why: "Uzman onayı atlanamamalı.",
  },
  {
    id: "search",
    node: "corporate_retrieval",
    name: "Her unsur kurumda aranıyor",
    why: "Onaylı her unsurun bir arama sonucu olmalı.",
  },
  {
    id: "gate-terms",
    node: "terminology_review",
    name: "Onaysız terimle istem yazılamıyor",
    why: "Terim onayı atlanamamalı.",
  },
  {
    id: "claims",
    node: "claim_assembly",
    name: "İstem ağacı doğru kuruluyor",
    why: "İlk istem bağımsız olmalı, bağımlılar kendinden önceki isteme bağlanmalı.",
  },
  {
    id: "ungrounded",
    node: "deterministic_claim_validation",
    name: "Kaynaksız özellik yakalanıyor",
    why: "İsteme “lazer modülü” yazılınca onay reddedilmeli.",
  },
  {
    id: "specification",
    node: "specification_generation",
    name: "Tarifname on iki bölüm",
    why: "Bölümlerin hepsi dolu olmalı.",
  },
  {
    id: "gate-export",
    node: "final_expert_review",
    name: "Onaysız tarifname indirilemiyor",
    why: "Son onay atlanamamalı.",
  },
  {
    id: "export",
    node: "final_expert_review",
    name: "Onaylı tarifname Word olarak iniyor",
    why: "Geçerli bir Word dosyası gelmeli.",
  },
  {
    id: "selective",
    node: "terminology_review",
    name: "Değişiklik yalnızca ilgili terimi etkiliyor",
    why: "Valfin işlevi değişince diğer terimlerin onayı korunmalı.",
  },
  {
    id: "outdated",
    node: "final_consistency_review",
    name: "Eskiyen tarifname indirilemiyor",
    why: "Değişiklikten önceki metin kullanılamamalı.",
  },
];

class Stopped extends Error {}

/** The action must be refused by the server, not merely hidden by the interface. */
async function refused(action: () => Promise<unknown>): Promise<Result> {
  try {
    await action();
    return { ok: false, seen: "Sunucu izin verdi" };
  } catch (e) {
    if (e instanceof ApiError && e.status >= 400 && e.status < 500)
      return { ok: true, seen: `Sunucu reddetti (${e.status})` };
    throw e;
  }
}

export async function runScenario(
  report: (id: string, result: Result | "running") => void,
  onProject: (key: string) => void,
  onExchange: (id: string, exchange: Exchange) => void,
): Promise<void> {
  const key = `TEST-${Date.now().toString(36).toUpperCase()}`;
  let current = "read";

  async function check(id: string, fn: () => Promise<Result>) {
    current = id;
    report(id, "running");
    report(id, await fn());
  }
  const advance = () =>
    advanceWorkflow(key, {
      paraphrase_claims: false,
      paraphrase_specification: false,
      acknowledge_critic: true,
    });
  const elements = async () => (await getAnalysis(key)).analysis?.snapshot.elements ?? [];
  const usable = async () => (await elements()).filter((e) => e.status === "verified");
  const approveTerm = (e: ElementRecord) =>
    reviewTerminology(key, {
      element_id: e.element_id,
      canonical_term: e.canonical_name,
      definition_text: `${e.canonical_name}: ${e.technical_function ?? "bu buluştaki işlevi"}`,
      decision: "approved",
    });

  watchExchanges((e) => onExchange(current, e));
  try {
    report("read", "running");
    // The text is invented, so an external model may see it.
    await createProject({
      project_key: key,
      title: SAMPLE_TITLE,
      technical_field: "akışkan kontrolü",
      data_classification: "public",
    });
    onProject(key);
    const files = await sampleFiles();
    for (const { role, file } of files) await uploadSource(key, file, undefined, role);
    await check("read", async () => {
      const { parsed_documents } = await listSources(key);
      const read = parsed_documents.filter((d) => d.spans.length > 0);
      const spans = read.reduce((n, d) => n + d.spans.length, 0);
      return { ok: read.length === 3, seen: `${read.length} belge, ${spans} paragraf` };
    });

    current = "elements";
    report("elements", "running");
    await advance();
    const found = await elements();
    if (!found.length) throw new Stopped("Hiç unsur çıkmadı");
    const title = (e: ElementRecord) => `${e.canonical_name} (${e.reference_numbers[0] ?? "-"})`;
    await check("elements", async () => ({
      ok: ["12", "20", "30"].every((n) => found.some((e) => e.reference_numbers.includes(n))),
      seen: found.map(title).join(", "),
    }));
    await check("evidence", async () => {
      const without = found.filter((e) => !e.evidence.length);
      return {
        ok: !without.length,
        seen: without.length
          ? `Kaynaksız: ${without.map(title).join(", ")}`
          : `${found.length} unsurun hepsinde kaynak var`,
      };
    });
    await check("leak", async () => {
      const leaked = found.filter(
        (e) => /kompres/i.test(e.canonical_name) || e.reference_numbers.includes("70"),
      );
      return { ok: !leaked.length, seen: leaked.length ? "Kompresör karıştı" : "Kompresör yok" };
    });
    await check("summary", async () => {
      const summary = (await getAnalysis(key)).analysis?.snapshot.summary ?? "";
      return {
        ok: summary.length > 40,
        seen: summary ? `${summary.split(/\s+/).length} kelime` : "Özet yok",
      };
    });
    await check("gate-analysis", () => refused(() => runCorporateRetrieval(key)));

    current = "search";
    report("search", "running");
    await reviewAnalysis(key, {});
    await advance();
    await check("search", async () => {
      const wanted = await usable();
      const { retrieval_runs } = await getRetrievalAndTerminology(key);
      const searched = wanted.filter((e) =>
        retrieval_runs.some((r) => r.element_id === e.element_id),
      );
      return {
        ok: wanted.length > 0 && searched.length === wanted.length,
        seen: `${searched.length} / ${wanted.length} unsur, ${retrieval_runs.reduce((n, r) => n + r.results.length, 0)} aday`,
      };
    });

    const strategy = async () => (await getStrategyAlternatives(key)).alternatives[0]?.targets;
    await check("gate-terms", async () => {
      const targets = (await strategy()) ?? [
        {
          target_id: "deneme",
          title: "Deneme",
          priority: "essential",
          element_ids: [(await usable())[0].element_id],
        },
      ];
      return refused(() => assembleClaims(key, targets));
    });

    current = "claims";
    report("claims", "running");
    for (const e of await usable()) await approveTerm(e);
    await advance();
    const targets = await strategy();
    if (!targets) throw new Stopped("Koruma seçeneği üretilmedi");
    await assembleClaims(key, targets);
    await check("claims", async () => {
      const claims = (await getClaims(key)).draft?.claims ?? [];
      const number = new Map(claims.map((c) => [c.claim_id, c.claim_number]));
      const linked = claims
        .slice(1)
        .every(
          (c) =>
            c.is_independent ||
            (c.depends_on_claim_ids.length > 0 &&
              c.depends_on_claim_ids.every((id) => (number.get(id) ?? 99) < c.claim_number)),
        );
      return {
        ok: Boolean(claims[0]?.is_independent) && linked,
        seen: `${claims.filter((c) => c.is_independent).length} bağımsız, ${claims.filter((c) => !c.is_independent).length} bağımlı istem`,
      };
    });
    await check("ungrounded", async () => {
      const claim = (await getClaims(key)).draft!.claims[0];
      const module = claim.modules[0];
      await editClaimModule(
        key,
        claim.claim_id,
        module.module_id,
        `${module.text} ve lazer modülü`,
      );
      const issues = (await getClaims(key)).draft?.validation_summary.issues ?? [];
      const result = await refused(() => approveFinalDraft(key));
      await editClaimModule(key, claim.claim_id, module.module_id, module.text);
      const caught = issues.some((i) => /lazer/i.test(i.message));
      return {
        ok: caught && result.ok,
        seen: `${caught ? "“lazer” işaretlendi" : "“lazer” işaretlenmedi"}, ${result.ok ? "onay reddedildi" : "onay verildi"}`,
      };
    });

    current = "specification";
    report("specification", "running");
    await approveFinalDraft(key);
    await advance();
    await check("specification", async () => {
      const sections = (await getSpecification(key)).specification?.sections ?? [];
      const filled = sections.filter((s) => s.content.trim());
      return {
        ok: sections.length === 12 && filled.length === 12,
        seen: `${filled.length} / ${sections.length} bölüm dolu`,
      };
    });
    await check("gate-export", () => refused(() => fetchExport(key, "specification")));
    await check("export", async () => {
      await approveSpecification(key);
      await advance();
      const file = await fetchExport(key, "specification");
      const signature = await file.slice(0, 2).text();
      return {
        ok: signature === "PK" && file.size > 1000,
        seen: `${Math.round(file.size / 1024)} KB dosya`,
      };
    });

    current = "selective";
    report("selective", "running");
    const all = await usable();
    const valve = all.find((e) => e.reference_numbers.includes("30"));
    if (!valve) throw new Stopped("Valf (30) bulunamadığı için denenemedi");
    await reviewAnalysis(key, {
      updated_functions: { [valve.element_id]: "akışkan debisini kademeli olarak sınırlar" },
    });
    await check("selective", async () => {
      const analysis = (await getAnalysis(key)).analysis;
      const { terminology_decisions } = await getRetrievalAndTerminology(key);
      const kept = all.filter((e) =>
        terminology_decisions.some(
          (t) =>
            t.element_id === e.element_id &&
            t.analysis_version_id === analysis?.id &&
            t.status === "approved",
        ),
      );
      return {
        ok: kept.length === all.length - 1 && !kept.includes(valve),
        seen: `${kept.length} / ${all.length} terimin onayı korundu`,
      };
    });
    await check("outdated", () => refused(() => fetchExport(key, "specification")));
  } catch (e) {
    report(current, {
      ok: false,
      seen: e instanceof Error ? e.message : String(e),
    });
  } finally {
    watchExchanges(null);
  }
}
