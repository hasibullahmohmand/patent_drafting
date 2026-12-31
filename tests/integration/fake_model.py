"""A stand-in for a paid model: answers every request by rule, without the network."""

import json
import re

from patent_api.main import SpanAwareMockLLMProvider

from packages.models.llm_gateway import LLMRequest, LLMResponse, LLMUsage

SUMMARY = "Buluş, akış hattındaki sıcaklığı ölçen ve gövdesiyle taşınan bir sensördür."


def _payload(prompt: str) -> dict:
    # The documents come first in a claim request and may hold brackets of their own.
    start = prompt.find('{"buluşun_adı"')
    return json.JSONDecoder().raw_decode(prompt[start if start >= 0 else prompt.index("{") :])[0]


def _extraction(request: LLMRequest) -> dict:
    out = SpanAwareMockLLMProvider._extract_from_prompt(request.user_prompt)
    ids = {e["element_id"]: f"E{n:02d}" for n, e in enumerate(out["elements"], start=1)}
    housing = next(
        (ids[e["element_id"]] for e in out["elements"] if "gövde" in e["canonical_name"].lower()),
        None,
    )
    for element in out["elements"]:
        element["element_id"] = ids[element["element_id"]]
        if element["element_id"] != housing:
            element["parent_element_id"] = housing
    for relation in out["relations"]:
        for end in ("subject_element_id", "target_element_id"):
            relation[end] = ids[relation[end]]
    # One part that exists nowhere: the program has to notice it.
    out["elements"].append(
        {
            "element_id": "E90",
            "canonical_name": "Lazer Modülü",
            "span_ids": out["elements"][0]["span_ids"],
            "quotes": ["Lazer modülü hattı tarar."],
        }
    )
    figure = re.search(r"Ekli çizimler, sırasıyla: Şekil \S+: ([^;\n]+)", request.user_prompt)
    if request.images and figure:
        out["elements"].append(
            {
                "element_id": "E91",
                "canonical_name": "Bağlantı Flanşı",
                "figure_file": figure[1].strip(),
                "visual_observation": "Gövdenin ucunda flanş görünüyor.",
            }
        )
    out["excluded_candidates"] = [{"name": "Kompresör", "reason": "Yalnızca önceki teknikte var."}]
    return out


def _general_definition(target: dict) -> dict:
    record = target["kayıtlar"][0]
    return {
        "sufficient": True,
        "general_definition": record["tanım"].rstrip(".").lower(),
        "used_definition_ids": [record["definition_id"]],
        "not_transferable": ["Eski patentin yerleşimi"],
    }


def _case_definition(target: dict) -> dict:
    if not target["görevi"]:
        return {"sufficient": False, "conflicts": ["Görevi kaynakta yazmıyor."]}
    whole = f"{target['bütünü']} içinde yer alan, " if target["bütünü"] else ""
    return {
        "sufficient": True,
        "case_definition": f"{whole}{target['görevi'].rstrip('.')}",
        "quotes": [target["görevi"]],
    }


def _joined_definition(target: dict) -> dict:
    return {
        "definition": f"{target['özgü_tanım']}, {target['genel_tanım']} niteliğinde bir "
        f"{target['ad'].lower()} [{target['id']}]",
        "omitted_general_points": ["Eski patentin malzemesi"],
    }


_DEFINITIONS = {
    "GeneralDefinitionsOutput": _general_definition,
    "CaseDefinitionsOutput": _case_definition,
    "DefinitionSynthesesOutput": _joined_definition,
}


def _claim_plan(request: LLMRequest) -> dict:
    """The first two elements work together; every other one refines them."""
    ids = [e["id"] for e in _payload(request.user_prompt)["unsurlar"]]
    feature = [{"text": "Akış hattında yer alır.", "span_ids": ["P1"]}]
    claims = [
        {
            "claim_id": "C1",
            "title": "Çalışan bütün",
            "independent": True,
            "base_element_ids": ids[:1],
            "characterizing_element_ids": ids[1:2],
            "features": feature,
        }
    ]
    claims += [
        {
            "claim_id": f"C{n}",
            "title": f"Ek sınırlama {n}",
            "independent": False,
            "parent_ids": ["C1"],
            "characterizing_element_ids": [i],
            "features": feature,
        }
        for n, i in enumerate(ids[2:], start=2)
    ]
    return {"subject_name": "Akış hattı ölçüm sistemi", "claims": claims}


def _claims(request: LLMRequest) -> dict:
    written = []
    for claim in _payload(request.user_prompt)["istemler"]:
        if claim["bağımsız"]:
            text = f"{', '.join(claim['temel'])} içeren, {', '.join(claim['ayırt_edici'])}"
        else:
            text = f"akış hattında yer alan {', '.join(claim['unsurlar'])}"
        written.append({"claim_id": claim["claim_id"], "text": text})
    return {"claims": written}


def _specification_intro(request: LLMRequest) -> dict:
    return {
        "technical_field": "Bu buluş, akış hattında kullanılan ölçüm sistemi ile ilgilidir",
        "background": [
            {"text": "Akış hatlarında basınç ölçülmektedir", "span_ids": ["P1"]},
            {"text": "Dayanaksız bir iddia bulunmaktadır", "span_ids": []},
        ],
        "objectives": [
            {"text": "Bu buluşla akış hattındaki basınç ölçülmektedir", "span_ids": ["P1"]}
        ],
        "figures": ["Bir akış hattının görünümüdür"] * len(request.images),
        "abstract": "Bu buluş, sensör [E01] içeren akış hattı ile ilgilidir",
    }


def _specification_body(request: LLMRequest) -> dict:
    payload = _payload(request.user_prompt)
    claims = {c["no"]: c for c in payload["istemler"]}
    described = []
    for number in payload["yazılacaklar"]:
        parts = ", ".join(claims[number]["unsurlar"])
        described.append(
            {
                "claim_number": number,
                "summary": "Buluşun bir uygulamasında, akış hattı yer almaktadır",
                "detail": f"Sistem, {parts} içermektedir. Akış hattındaki basınç ölçülmektedir",
                "figure_numbers": [1, 99],
            }
        )
    return {
        "claims": described,
        "operating_principle": [
            {"text": "Sensör [E01] akış hattındaki basıncı ölçmektedir", "span_ids": ["P1"]}
        ],
    }


def answer(request: LLMRequest) -> dict:
    name = request.output_schema_name
    if name == "ExtractionOutput":
        return _extraction(request)
    if name in _DEFINITIONS:
        targets = _payload(request.user_prompt)["hedef_unsurlar"]
        return {"definitions": [{"element": t["id"], **_DEFINITIONS[name](t)} for t in targets]}
    if name == "VisualAnalysisOutput":
        figure = re.search(r"Figure:\s*(\S+)", request.user_prompt)[1]
        return {"figure_number": figure, "observations": [], "relations": []}
    if name == "InventionAnalysisLLMOutput":
        return {
            "invention_title": "Akış hattı",
            "technical_field": "akışkan kontrolü",
            "invention_summary": SUMMARY,
            "technical_problem": {"text": "Uydurma kaynak.", "span_ids": ["olmayan"]},
        }
    if name == "ClaimPlanLLMOutput":
        return _claim_plan(request)
    if name == "ClaimGenerationLLMOutput":
        return _claims(request)
    if name == "SpecificationIntroLLMOutput":
        return _specification_intro(request)
    if name == "SpecificationBodyLLMOutput":
        return _specification_body(request)
    if name == "ParaphraseLLMOutput":
        return {"proposed_text": _payload(request.user_prompt)["original_text"]}
    return {}


class FakeModel:
    """Replaces ``OpenRouterLLMProvider.generate_json`` and remembers the requests."""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []

    def names(self) -> list[str]:
        return [r.output_schema_name for r in self.requests]

    def generate_json(self, provider, request: LLMRequest, *, timeout_seconds: float):
        self.requests.append(request)
        return LLMResponse(
            provider_id=provider.spec.provider_id,
            model_id=provider.spec.model_id,
            model_version="1",
            prompt_version=request.prompt_version,
            raw_json=json.dumps(answer(request), ensure_ascii=False),
            usage=LLMUsage(input_tokens=900, output_tokens=200, total_tokens=1100),
            estimated_cost_usd=0.002,
        )
