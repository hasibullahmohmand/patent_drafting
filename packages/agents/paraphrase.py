"""Paraphrase agent: rewrites an approved text without changing its meaning or scope.

The model may only change the wording. Code checks what must stay: the name at the end, every
part that is mentioned, and the numbers. The critic checks that no feature was added.
"""

import re
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.critic import check_support
from packages.agents.element_definitions import ends_with_name, tidy
from packages.agents.invention_analysis import mentions
from packages.agents.relations import PLACES
from packages.domain.schemas import Schema

MAX_ATTEMPTS = 2
UNCHANGED = "Model farklı bir metin yazamadı."
QUANTITIES = ("en az bir", "en az iki", "en az üç", "birden fazla", "birinci", "ikinci", "tek")

SYSTEM_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Verilen tanımı farklı sözcüklerle veya farklı cümle kuruluşuyla yeniden yaz.

Kurallar:
1. Teknik anlam ve kapsam aynı kalsın. Özellik ekleme, çıkarma, daraltma.
2. Parça adlarını ve sayıları aynen koru.
3. Tanım tek bir isim tamlaması olsun ve unsurun adıyla bitsin."""


class Rewrite(Schema):
    text: str = Field(min_length=1, description="The rewritten definition")


@dataclass(frozen=True)
class RewriteResult:
    text: str
    warnings: list[str] = field(default_factory=list)
    is_safe: bool = True  # False: a part, a number or the ending changed; must not replace the old text


def changed_scope(old: str, new: str, name: str, other_names: list[str]) -> list[str]:
    """What code can see: a lost or added part, number or quantity."""
    problems = []
    if not ends_with_name(new, name):
        problems.append(f"'{name}' ile bitmiyor.")
    for other in other_names:
        if other != name and mentions(old, other) != mentions(new, other):
            problems.append(f"'{other}' {'çıkarılmış' if mentions(old, other) else 'eklenmiş'}.")
    if sorted(re.findall(r"\d+(?:[.,]\d+)?", old)) != sorted(re.findall(r"\d+(?:[.,]\d+)?", new)):
        problems.append("Sayılar değişmiş.")
    for quantity in QUANTITIES:
        if quantity == "en az bir" and not any(q in old.lower() for q in QUANTITIES[:4]):
            continue  # adding it is normal patent style
        if (quantity in old.lower()) != (quantity in new.lower()):
            problems.append(f"'{quantity}' {'çıkarılmış' if quantity in old.lower() else 'eklenmiş'}.")
    if new.strip().lower() == old.strip().lower():
        problems.append(UNCHANGED)
    # 'gövdenin üzerinde bulunan kapak' -> 'gövdenin üzerindeki açıklığı kapatan kapak': now the opening is there
    moved = re.search(rf"\b({PLACES})ki (?!(?:en az \w+ )?{re.escape(name.lower())})", new.lower())
    if moved and moved[1] in old.lower() and f"{moved[1]}ki" not in old.lower():
        problems.append(f"'{moved[1]}' artık başka bir sözcüğü anlatıyor.")
    return problems


def rewrite_definition(
    llm: BaseChatModel, name: str, text: str, other_names: list[str], direction: str = ""
) -> RewriteResult:
    """`direction` is the wish of the expert, e.g. 'daha kısa' or 'işlevi öne al'."""
    model = llm.with_structured_output(Rewrite, include_raw=True)
    request = f"UNSUR: {name}\nTANIM: {text}\nİSTEK: {direction or 'farklı bir söyleyiş'}"
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(request)]
    best: RewriteResult | None = None
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke(messages)["parsed"]
        if answer is None:
            continue
        new = tidy(answer.text, [name, *other_names], text)
        problems = changed_scope(text, new, name, other_names)
        if best is None or len(problems) < len(best.warnings):
            best = RewriteResult(new, problems, not problems)
        if not problems:
            break
        feedback = "Şu hataları düzelt ve yeniden yaz:\n- " + "\n- ".join(problems)
        messages = [*messages[:2], AIMessage(answer.text), HumanMessage(feedback)]
    if best is None:
        raise ValueError("The model gave no valid answer.")
    try:
        added = [f"'{issue.quote}': {issue.explanation}" for issue in check_support(llm, best.text, text)]
    except ValueError:
        added = ["Denetçi bu metni kontrol edemedi."]
    return RewriteResult(best.text, [*best.warnings, *added], best.is_safe)
