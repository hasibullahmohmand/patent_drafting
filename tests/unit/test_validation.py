from copy import deepcopy

from langchain_core.runnables import RunnableLambda

from packages.agents.claims import ApprovedDefinition, ClaimPlan, write_claims
from packages.agents.critic import SupportCheck
from packages.agents.validation import (
    add_evidence, claim_review, claim_traceability, resolve_review, source_text, specification_review,
)
from packages.rag.corporate_search import remove_reference_numbers


class Critic:
    def __init__(self, quote="", unavailable=False):
        self.quote = quote
        self.unavailable = unavailable
        self.requests = []

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.requests.append(messages[1].content)
            if self.unavailable:
                return {"parsed": None}
            return {"parsed": SupportCheck(unsupported=[{"quote": self.quote, "explanation": "Kaynakta destek bulunamadı."}] if self.quote else [])}
        return RunnableLambda(answer)


def state():
    definitions = [ApprovedDefinition("gövde", "yük taşıyan gövde", ["P0001-R2"]), ApprovedDefinition("kapak", "gövdeye bağlanan kapak")]
    plan = ClaimPlan(independent=["gövde", "kapak"], new=["kapak"])
    result = write_claims("Test Sistemi", definitions, plan)
    return {"text": "Gövde yük taşır. Kapak gövdeye bağlanır.", "references": result.references,
            "claims": [c.model_dump() for c in result.claims], "plan": plan.model_dump(),
            "elements": [{"name": "gövde", "evidence": "Gövde yük taşır.", "report_numbers": [1]},
                         {"name": "kapak", "evidence": "Uzman ekledi.", "report_numbers": []}],
            "definitions": [{"name": d.name, "text": d.text, "source_ids": d.source_ids} for d in definitions]}


def sections(s):
    return [{"title": title, "paragraphs": paragraphs, "warnings": []} for title, paragraphs in [
        ("TEKNİK ALAN", ["Bu buluş bir test sistemi ile ilgilidir."]), ("ÖNCEKİ TEKNİK", ["Teknik sorun kaynakta açıklanmıştır."]),
        ("BULUŞUN KISA AÇIKLAMASI", [s["claims"][0]["text"]]), ("ŞEKİLLERİN KISA AÇIKLAMASI", ["Çizim bulunmamaktadır."]),
        ("PARÇA REFERANSLARI", [f"{n}. {name}" for n, name in s["references"].items()]),
        ("BULUŞUN DETAYLI AÇIKLAMASI", [s["claims"][0]["text"]])]]


def test_current_source_is_used_instead_of_approved_or_historical_definition_text():
    s = state()
    s["definitions"][0]["text"] = "titanyum gövde"
    s["claims"][0]["text"] = s["claims"][0]["text"].replace("Yük taşıyan", "Titanyumdan üretilmiş")
    critic = Critic("titanyumdan üretilmiş")
    review = claim_review(critic, s, s["claims"])
    assert not review["passed"] and any(i["code"] == "unsupported_feature" for i in review["issues"])
    source_part = critic.requests[0].split("TASLAK")[0]
    assert "titanyum" not in source_part


def test_same_words_with_a_reversed_relation_are_not_filtered_out():
    s = state()
    s["claims"][0]["text"] = s["claims"][0]["text"].replace("gövdeye (2) bağlanan kapak (3)", "kapağa (3) bağlanan gövde (2)")
    review = claim_review(Critic("kapağa bağlanan gövde"), s, s["claims"])
    assert any(i["code"] == "unsupported_feature" for i in review["issues"])


def test_unavailable_critic_does_not_approve_and_can_be_retried():
    s = state()
    review = claim_review(Critic(unavailable=True), s, s["claims"])
    assert not review["checked"] and not review["passed"]
    s["claims_review"] = review
    assert claim_review(Critic(), s, s["claims"])["passed"]


def test_expert_resolution_requires_a_real_source_quote_and_is_bound_to_the_draft():
    s = state()
    critic = Critic("yük taşıyan")
    review = claim_review(critic, s, s["claims"])
    issue = next(i for i in review["issues"] if i["resolvable"])
    resolution = {"issue_id": issue["id"], "evidence": "Gövde yük taşır.", "reason": "İşlev bu kaynak cümlesinde açıkça belirtilmiştir."}
    assert resolve_review(review, [resolution], s)["passed"]
    invalid = {**resolution, "evidence": "Kaynakta hiç bulunmayan bir cümle."}
    assert not resolve_review(review, [invalid], s)["passed"]
    s["claims_review"] = review
    changed = deepcopy(s["claims"])
    changed[0]["text"] = changed[0]["text"].replace("Yük taşıyan", "Dikey yük taşıyan")
    newer = claim_review(critic, s, changed)
    assert newer["fingerprint"] != review["fingerprint"]
    assert not resolve_review(newer, [resolution], s)["passed"]


def test_missing_references_and_planned_elements_are_structural_failures():
    s = state()
    s["claims"][0]["text"] = "Kapak içeren bir test sistemi (1)."
    review = claim_review(Critic(), s, s["claims"])
    codes = {i["code"] for i in review["issues"]}
    assert {"missing_reference", "missing_element"} <= codes
    assert all(not i["resolvable"] for i in review["issues"])


def test_dependency_text_must_match_the_actual_parent():
    s = state()
    s["claims"].append({"number": 2, "depends_on": 1, "text": "İstem 3'e göre kapak (3) içeren test sistemi (1)."})
    assert any(i["code"] == "invalid_dependency" for i in claim_review(Critic(), s, s["claims"])["issues"])


def test_explicit_prior_art_notes_never_support_current_claims():
    s = state()
    s["expert_evidence"] = add_evidence(s, [{"text": "Eski sistemde titanyum kullanılmaktadır.", "source": "Eski patent, sayfa 2", "kind": "prior_art"}])
    assert "titanyum" not in source_text(s) and "titanyum" in source_text(s, background=True)


def test_specification_checks_support_in_both_directions():
    s = state()
    critic = Critic()
    review = specification_review(critic, s, sections(s))
    assert review["passed"]
    plain = remove_reference_numbers(s["claims"][0]["text"])  # the numerals are checked by code
    assert any("İstem" not in request and plain in request.split("TASLAK")[-1] for request in critic.requests)
    assert any(s["claims"][0]["text"] in request.split("TASLAK")[0] for request in critic.requests)


def test_placeholder_and_modified_reference_list_cannot_be_approved():
    s = state()
    data = sections(s)
    data[1]["paragraphs"] = ["[UZMAN: Kaynak ekleyin.]"]
    data[4]["paragraphs"] = ["2. şase"]
    codes = {i["code"] for i in specification_review(Critic(), s, data)["issues"]}
    assert {"incomplete_section", "wrong_reference"} <= codes


def test_traceability_separates_corporate_sources_from_current_evidence():
    s = state()
    rows = claim_traceability(s, s["claims"])
    body = next(r for r in rows if r["element"] == "gövde")
    cap = next(r for r in rows if r["element"] == "kapak")
    assert body["corporate_source_ids"] == ["P0001-R2"] and body["evidence_in_source"]
    assert not cap["evidence_in_source"] and cap["corporate_source_ids"] == []


def test_expert_can_accept_a_finding_of_the_model_but_not_a_structural_error():
    s = state()
    review = claim_review(Critic("Yük taşıyan"), s, s["claims"])
    checked = [{"issue_id": i["id"], "evidence": "", "reason": "Uzman kontrol etti ve doğru buldu."} for i in review["issues"]]
    assert review["issues"] and resolve_review(review, checked, s)["passed"]
    s["claims"][0]["text"] = s["claims"][0]["text"].replace("(2)", "")
    broken = claim_review(Critic(), s, s["claims"])
    checked = [{"issue_id": i["id"], "evidence": "", "reason": "Uzman kontrol etti ve doğru buldu."} for i in broken["issues"]]
    assert not resolve_review(broken, checked, s)["passed"]
