"""Critic agent: looks for mistakes in a draft before the expert sees it.

Two kinds of checks:
- rules that code can decide with certainty (sentence count, reference numerals, terms)
- one question that needs language understanding: is every feature supported by the invention?
"""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.domain.schemas import Claim, CriticReport, Issue, IssueType, Schema
from packages.rag.corporate_search import normalize

MAX_ATTEMPTS = 2
PARENTHESES = re.compile(r"\(([^()]{1,25})\)")
NUMERAL = re.compile(r"\d+[a-zA-Z]?|[A-Z]|[IVX]+")  # 12, 12a, K, II; but not FPGA or "vb."
SENTENCE_END = re.compile(r"[.!?]\s+(?=[A-ZÇĞİÖŞÜ])")
SOFTENED = {"k": ("ğ", "g"), "ç": ("c",), "t": ("d",), "p": ("b",)}  # yatak -> yatağı

SYSTEM_PROMPT = """Sen titiz bir patent denetçisisin.
TASLAK içindeki teknik özelliklerin BULUŞ BİLGİSİ ile desteklenip desteklenmediğini kontrol et.

Kurallar:
1. BULUŞ BİLGİSİ içinde olmayan özellik, malzeme, ölçü, işlev veya bağlantıyı bildir.
2. Aynı anlamın farklı sözcüklerle söylenmesi hata değildir.
3. quote alanına TASLAK içindeki sorunlu sözcükleri harfi harfine kopyala.
4. Sorun yoksa boş liste döndür. Emin olmadığın şeyi uydurma."""


class UnsupportedFeature(Schema):
    quote: str = Field(min_length=1, description="Words copied exactly from the draft")
    explanation: str = Field(description="Why the invention does not support this")


class SupportCheck(Schema):
    unsupported: list[UnsupportedFeature]


def softened_forms(base: str) -> list[str]:
    """The word itself and its form before a vowel: yatak, yatağ."""
    return [base] + [base[:-1] + letter for letter in SOFTENED.get(base[-1], ())]


def is_same_word(base: str, word: str) -> bool:
    """Compare a word with its dictionary form, allowing Turkish suffixes."""
    forms = softened_forms(base)
    if len(base) > 3 and base[-1] in "ıiuü":
        forms.append(base[:-1])  # birimi -> birimleri
    if len(base) > 4 and base[-2:] in ("sı", "si", "su", "sü"):
        forms.append(base[:-2])  # uzantısı -> uzantıları
    if len(base) > 4 and base[-2] in "ıiuü":
        forms.append(base[:-2] + base[-1])  # kısım -> kısma
    return word.startswith(tuple(forms))


def ends_with_term(text: str, term: str) -> bool:
    """True if the text ends with the term, e.g. '... yakıt tankının' and 'yakıt tankı'."""
    expected = re.findall(r"\w+", normalize(term))
    found = re.findall(r"\w+", normalize(text))[-len(expected):]
    return len(found) == len(expected) and all(is_same_word(e, f) for e, f in zip(expected, found))


def check_references(text: str, references: dict[str, str]) -> list[Issue]:
    """Check every 'term (numeral)' pair. `references` maps numerals to element names."""
    issues = []
    for match in PARENTHESES.finditer(text):
        before = text[: match.start()].rstrip()
        numerals = [n.strip() for n in match.group(1).split(",")]
        if not all(NUMERAL.fullmatch(n) for n in numerals):
            continue  # an abbreviation or a note, not a reference
        quote = " ".join(before.split()[-3:] + [match.group(0)])
        for numeral in numerals:
            if numeral not in references:
                explanation = f"({numeral}) unsur listesinde yok."
                issues.append(Issue(type=IssueType.WRONG_REFERENCE, quote=quote, explanation=explanation))
        if len(numerals) != 1 or numerals[0] not in references:
            continue
        name = references[numerals[0]]
        if ends_with_term(before, name):
            continue
        other = [n for n, element in references.items() if ends_with_term(before, element)]
        if other:
            issue_type, explanation = IssueType.WRONG_REFERENCE, f"Doğru numara ({other[0]}) olmalı."
        else:
            issue_type, explanation = IssueType.INCONSISTENT_TERM, f"Terim '{name}' olmalı."
        issues.append(Issue(type=issue_type, quote=quote, explanation=explanation))
    return issues


def check_one_sentence(claim: Claim) -> list[Issue]:
    """Turkish patent rules require each claim to be a single sentence."""
    if not SENTENCE_END.search(claim.text):
        return []
    explanation = f"{claim.number}. istem tek cümle olmalı."
    return [Issue(type=IssueType.NOT_ONE_SENTENCE, quote=claim.text[:80], explanation=explanation)]


def check_support(llm: BaseChatModel, draft: str, invention: str) -> list[Issue]:
    """Ask the model which features are not supported by the invention."""
    model = llm.with_structured_output(SupportCheck, include_raw=True)
    messages = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"BULUŞ BİLGİSİ\n{invention}\n\nTASLAK\n{draft}"),
    ]
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke(messages)["parsed"]
        if answer is not None:
            return [
                Issue(type=IssueType.UNSUPPORTED_FEATURE, quote=item.quote, explanation=item.explanation)
                for item in answer.unsupported
                if normalize(item.quote) in normalize(draft)  # the critic can be wrong too
            ]
    # Never approve a draft that could not be checked.
    raise ValueError("The critic gave no valid answer.")


def review_definition(llm: BaseChatModel, definition: str, invention: str) -> CriticReport:
    """Review one definition option. It has no reference numerals yet."""
    return CriticReport(issues=check_support(llm, definition, invention))


def review_claims(
    llm: BaseChatModel, claims: list[Claim], references: dict[str, str], invention: str
) -> CriticReport:
    """Review a complete claim set."""
    issues: list[Issue] = []
    for claim in claims:
        issues += check_one_sentence(claim)
        issues += check_references(claim.text, references)
        issues += check_support(llm, claim.text, invention)
    return CriticReport(issues=issues)
