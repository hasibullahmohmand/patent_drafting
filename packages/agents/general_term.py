"""One common name for parts that can replace each other, so that claim 1 does not protect only one of them.

'Kancaya alternatif olarak vida veya mandal kullanılabilir': if claim 1 names the hook, a
product with screws is outside of it. The model proposes a common name; code checks the form, and the
expert decides, because a wider claim is also closer to the earlier patents.
"""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.claims import clean, mentioned
from packages.agents.invention_analysis import split_sentences
from packages.domain.schemas import Schema
from packages.rag.corporate_search import normalize

MAX_ATTEMPTS = 2
MAX_WORDS = 4
REPLACES = re.compile(r"\b(alternatif\w*|yerine|bunun dışında)\b", re.IGNORECASE)

GENERAL_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Buluşta aynı görevi yapan ve birbirinin YERİNE kullanılabilen unsurlar varsa, onlar için bağımsız istemde kullanılacak ortak bir ad öner.
- members: birbirinin yerine geçen unsurlar. Yalnızca UNSURLAR listesindeki adları, harfi harfine yaz.
- name: hepsini kapsayan, görevi anlatan kısa bir ad. Üyelerden birinin adı olmasın, en fazla dört kelime.
- definition: ortak görevi ve bağlantıyı anlatan tek bir isim tamlaması. "en az bir" ve ortak ad ile bitsin.

Kurallar:
1. Birlikte çalışan unsurlar birbirinin alternatifi değildir. Yalnızca metinde alternatif olduğu yazanları al.
2. Tanıma yalnızca bütün üyeler için geçerli olan ve metinde yazan bilgileri koy. Üyelerin adını tanımda kullanma.
3. Diğer unsurların adını listedeki gibi yaz. Numara yazma.
4. Böyle unsurlar yoksa members boş, name ve definition boş metin olsun."""


class GeneralTerm(Schema):
    name: str = ""
    definition: str = ""
    members: list[str] = Field(default_factory=list)


def alternatives_in(text: str, names: list[str]) -> bool:
    """Is it worth asking? A sentence says that something replaces something, and names at least one part."""
    return any(REPLACES.search(sentence) and mentioned(sentence, names) for sentence in split_sentences(text))


def form_problems(term: GeneralTerm, names: list[str]) -> list[str]:
    name, text = normalize(term.name), normalize(clean(term.definition))
    problems = []
    if not name or len(name.split()) > MAX_WORDS or name in {normalize(n) for n in names}:
        problems.append("name kısa, yeni bir ad olmalı; listedeki adlardan biri olamaz.")
    if not name or not text.endswith(f"en az bir {name}"):
        problems.append("definition 'en az bir' ve ortak ad ile bitmeli.")
    if used := mentioned(term.definition, term.members):
        problems.append(f"definition içinde üyelerin adı geçmemeli: {', '.join(used)}.")
    return problems


def suggest_general_term(llm: BaseChatModel, text: str, functions: dict[str, str]) -> dict:
    """{'name', 'text', 'members'} or {} if no parts replace each other. `functions`: name -> what the part does."""
    names = list(functions)
    if not alternatives_in(text, names):
        return {}
    known = {normalize(name): name for name in names}
    model = llm.with_structured_output(GeneralTerm, include_raw=True)
    messages = [SystemMessage(GENERAL_PROMPT), HumanMessage(
        f"BULUŞ\n{text}\n\nUNSURLAR\n" + "\n".join(f"- {name}: {function}" for name, function in functions.items()))]
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke(messages)["parsed"]
        if answer is None:
            continue
        members = list(dict.fromkeys(known[normalize(m)] for m in answer.members if normalize(m) in known))
        if len(members) < 2:
            return {}
        answer = GeneralTerm(name=answer.name.strip(), definition=clean(answer.definition), members=members)
        if not (problems := form_problems(answer, names)):
            return {"name": answer.name, "text": answer.definition, "members": members}
        messages = [*messages[:2], HumanMessage(f"Önceki cevabın: {answer.model_dump_json()}\nDüzelt: {' '.join(problems)}")]
    return {}


def checked_general_term(term: dict | None, names: list[str]) -> dict:
    """The answer of the expert, or {}. The expert can change the name and the definition."""
    if not term:
        return {}
    members = [name for name in names if name in term["members"]]
    checked = GeneralTerm(name=term["name"].strip(), definition=clean(term["text"]), members=members)
    problems = form_problems(checked, names)
    if len(members) < 2 or problems:
        raise ValueError(" ".join(["Ortak ad kullanılamadı.", *problems]) if problems else "Ortak ad en az iki unsuru kapsamalı.")
    return {"name": checked.name, "text": checked.definition, "members": members}
