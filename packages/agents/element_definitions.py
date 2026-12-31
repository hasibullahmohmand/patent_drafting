"""Definition agent: writes three definition options for one technical element.

Flow: corporate records -> model -> checks in code -> (if needed) retry with feedback.
If the model keeps copying old patents, the last attempt hides the records from it.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from packages.agents.invention_analysis import ENDING, mentions
from packages.domain.schemas import DefinitionSuggestions, TechnicalElement
from packages.rag.corporate_search import CorporateRecord, normalize

MAX_ATTEMPTS = 3
MIN_SPELLING = 0.85  # flaş/flanş is 0.89, kanal/kanat is 0.80
COPIED = "başka patentten özellik taşınmış"

# Words that belong to patent style, not to a particular invention.
STYLE_WORDS = normalize(
    """bir en az iki üç adet ve veya ile için gibi göre olan olarak olacak bulunan yer alan sahip
    üzerinde üzerindeki içerisinde içerisine içinde arasında tarafından vasıtasıyla sayesinde
    sağlayan sağlayacak olanak imkan veren şekilde bu sayede söz konusu birinci ikinci
    kullanılan edilen eden yapan konulan konulmuş konumlanan konumlandırılan yerleştirilen her birbirine karşılıklı uygun bağlı"""
).split()

SYSTEM_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Verilen teknik unsur için üç tanım önerisi yaz:
- 1. öneri yalnızca unsurun işlevini anlatsın.
- 2. öneri yalnızca unsurun diğer parçalarla bağlantısını anlatsın.
- 3. öneri işlevi ve bağlantıyı birlikte anlatsın.
Bağlantı belirtilmemişse üç öneri de işlevi farklı cümle kuruluşlarıyla anlatsın.

Kurallar:
1. Unsur adını harfi harfine kullan, eş anlamlısını yazma.
2. Yalnızca "BU BULUŞ" bölümündeki bilgileri kullan. Orada olmayan özellik, ölçü veya malzeme ekleme.
3. "KURUMSAL KAYITLAR" başka patentlerdendir ve yalnızca cümle kuruluşu için örnektir. Kayıtları kopyalama, oradaki parça, işlev veya özellikleri bu buluşa taşıma.
4. İfade biçimini örnek aldığın kayıtların kimliğini source_ids alanına yaz. Kayıt kullanmadıysan boş bırak.
5. Parantez içinde referans numarası yazma.
6. Her tanım tek bir isim tamlaması olsun ve unsurun adıyla bitsin.

ÖRNEK
Unsur: toz kapağı
İşlevi: Tozun girmesini engelliyor.
Bağlantıları ve metindeki cümleler:
- Toz kapağı yuvanın üzerine takılıyor ve tozun girmesini engelliyor.
Doğru cevap:
1. tozun girmesini engelleyen toz kapağı
2. yuvanın üzerine takılan toz kapağı
3. yuvanın üzerine takılan ve tozun girmesini engelleyen toz kapağı"""


@dataclass(frozen=True)
class DefinitionResult:
    output: DefinitionSuggestions
    records: list[CorporateRecord]
    attempts: int
    problems: list[str]  # still open after the last attempt; the expert must see these
    used_records: bool  # False if there were no records or they had to be hidden


def describe_invention(element: TechnicalElement, title: str) -> str:
    """Everything we really know about this element in the new invention."""
    relations = "\n".join(f"- {relation}" for relation in element.relations) or "- belirtilmemiş"
    return f"Başlık: {title}\nUnsur: {element.name}\nİşlevi: {element.function}\nBağlantıları ve metindeki cümleler:\n{relations}"


def build_request(element: TechnicalElement, title: str, records: list[CorporateRecord]) -> str:
    """Collect everything the model is allowed to know (the context)."""
    examples = "\n".join(f"[{r.source_id}] {r.definition}" for r in records) or "Uygun kayıt yok."
    return f"BU BULUŞ\n{describe_invention(element, title)}\n\nKURUMSAL KAYITLAR\n{examples}"


def root(word: str) -> str:
    """Rough word root: undo consonant softening and cut common verb endings."""
    word = word.translate(str.maketrans("ğdbc", "ktpç"))  # deliğe -> delike, kanadı -> kanatı
    return re.sub(r"(?<=\w{3})([ıiuü]yor|erek|arak|en|an|er|ar|ir|ır|ur|ür)$", "", word)


def same_root(first: str, second: str) -> bool:
    """'giren' and 'girer' match, 'kanal' and 'kanat' do not."""
    short, long = sorted((root(first), root(second)), key=len)
    if short == long or (len(short) >= 5 and short[:5] == long[:5]):
        return True
    if len(short) < 3 or not long.startswith(short):
        return False  # 'bu' is not the root of 'burç'
    return len(short) >= 4 or len(long) - len(short) <= 2  # 'pim' and 'pimin', not 'yer' and 'yerleşen'


def new_words(text: str, invention: str) -> list[str]:
    """Words of the text that have no basis in this invention."""
    known = re.findall(r"\w+", normalize(invention)) + STYLE_WORDS
    unique = dict.fromkeys(re.findall(r"\w+", normalize(text)))
    return [word for word in unique if not any(same_root(word, k) for k in known)]


def copied_words(text: str, invention: str, records: list[CorporateRecord]) -> list[str]:
    """Words that come from an old patent and have no basis in this invention."""
    old = set(re.findall(r"\w+", normalize(" ".join(record.definition for record in records))))
    return [word for word in new_words(text, invention) if any(same_root(word, o) for o in old)]


VOWEL_STEMS = ("taşı", "koru", "tanı", "oku", "yürü", "soğu", "kuru", "eri", "ısı", "sürü")
VOWEL = "[aeıioöuü]"


def participle(verb: str) -> str:
    """'kapatır' -> 'kapatan', 'taşır' -> 'taşıyan', 'bağlar' -> 'bağlayan', 'iter' -> 'iten'."""
    ending = "an" if re.findall(VOWEL, verb[:-1])[-1] in "aıou" else "en"
    stem = verb[:-1]
    if stem.endswith(VOWEL_STEMS) or (stem[-1] in "ae" and len(re.findall(VOWEL, stem)) > 2) or stem.endswith(("la", "le")):
        return f"{stem}y{ending}"
    return f"{stem[:-1]}{ending}"


def verbs_to_participles(text: str, invention: str) -> str:
    """'açıklığı kapatır en az bir kapak' -> 'açıklığı kapatan en az bir kapak'.

    A word is a verb only if a sentence of the invention ends with it: 'silindir' is not one.
    """
    for word in re.findall(r"\b\w+[aeıiuü]r\b", text)[:5]:
        if re.search(rf"\b{word}\s*(?:[.!]|$)", invention, flags=re.MULTILINE | re.IGNORECASE):
            text = re.sub(rf"\b{word}\b", participle(word), text)
    return text


def tidy(text: str, names: list[str], invention: str) -> str:
    """Mistakes of small models that code can correct without changing the meaning.

    'flaşın üzerindeki' -> 'flanşın üzerindeki' (a part of this invention, misspelled)
    'kenetlenen en az bir, gövdeye bağlı flanş' -> 'kenetlenen, gövdeye bağlı flanş'
    """
    text = verbs_to_participles(text, invention)
    parts = {word for name in names for word in normalize(name).split() if len(word) > 3}
    for word in dict.fromkeys(re.findall(r"\w+", text)):
        plain = normalize(word)
        if len(plain) < 4 or not new_words(plain, f"{invention} {' '.join(names)}"):
            continue
        # compare with the beginning of the word, the rest is its ending: flaş|ın
        close = [(SequenceMatcher(None, part, plain[:n]).ratio(), n, part)
                 for part in parts for n in range(max(3, len(part) - 1), min(len(plain), len(part) + 1) + 1)
                 if plain[n - 1] == part[-1] and ENDING.fullmatch(plain[n:])]  # not 'kana|la' for 'kanat'
        score, length, part = max(close, default=(0, 0, ""))
        if score >= MIN_SPELLING:
            text = re.sub(rf"\b{word}\b", part + word[length:], text)
    return re.sub(r"\s*\ben az bir\s*,", ",", text).lstrip(", ")


def ends_with_name(text: str, name: str) -> bool:
    """98% of the experts' definitions end with the name of the element (plural is fine)."""
    return re.search(rf"\b{re.escape(normalize(name))}(ler|lar)?[\s.,;:]*$", normalize(text)) is not None


def add_at_least(text: str, name: str, invention: str) -> str:
    """'... tutan braket' -> '... tutan en az bir braket', or 'en az iki' if the invention has two.

    Experts write this in 44% of first definitions. Code does it because a small model puts
    the words in the wrong place ("en az bir dişliyle dönen kanatçık") and changes the meaning.
    """
    numbers = "iki|üç|dört|beş|altı"
    stated = re.search(rf"\b({numbers}) (?:adet )?{re.escape(normalize(name))}\b", normalize(invention))
    ending = re.search(rf"(?:\bbir )?(?P<name>\b{re.escape(name)})[\s.,;:]*$", text, flags=re.IGNORECASE)
    if not ending or re.search(rf"\b(en az|tek|her|{numbers})( bir)? *$", normalize(text[: ending.start()])):
        return text  # not a definition, or it already has a number
    return f"{text[: ending.start()]}en az {stated.group(1) if stated else 'bir'} {ending['name']}"


def find_problems(
    output: DefinitionSuggestions, element: TechnicalElement, title: str, records: list[CorporateRecord]
) -> list[str]:
    """Rules that code can check, so we do not ask a model."""
    problems = []
    known_ids = {record.source_id for record in records}
    invention = describe_invention(element, title)
    if normalize(output.element_name) != normalize(element.name):
        problems.append(f"element_name tam olarak '{element.name}' olmalı.")
    texts = [normalize(s.text) for s in output.suggestions]
    if len(set(texts)) < len(texts):
        problems.append("Üç öneri birbirinden farklı olmalı.")
    for number, suggestion in enumerate(output.suggestions, start=1):
        if normalize(element.name) not in texts[number - 1]:
            problems.append(f"{number}. öneride '{element.name}' adı geçmiyor.")
        elif not ends_with_name(suggestion.text, element.name):
            problems.append(f"{number}. öneri '{element.name}' ile bitmiyor. Cümle değil, isim tamlaması yaz.")
        invented = sorted(set(suggestion.source_ids) - known_ids)
        if invented:
            problems.append(f"{number}. öneride olmayan kaynak yazılmış: {', '.join(invented)}.")
        copied = copied_words(suggestion.text, invention, records)
        if copied:
            problems.append(
                f"{number}. öneriye {COPIED}: {', '.join(copied)}. "
                "Bunları çıkar, yalnızca BU BULUŞ bölümünü anlat."
            )
    return problems


def remove_invented_sources(output: DefinitionSuggestions, known_ids: set[str]) -> DefinitionSuggestions:
    """A source that does not exist must never reach the expert."""
    cleaned = [
        s.model_copy(update={"source_ids": [i for i in s.source_ids if i in known_ids]})
        for s in output.suggestions
    ]
    return output.model_copy(update={"suggestions": cleaned})


def suggest_definitions(
    llm: BaseChatModel,
    element: TechnicalElement,
    title: str,
    records: list[CorporateRecord],
    other_names: list[str] | None = None,
    old_names: dict[str, str] | None = None,
) -> DefinitionResult:
    """Run the agent. Pass an empty `records` list to test the model without RAG.

    `old_names`: {name in the document: name that the expert chose}; the old ones must not be in a definition.
    """
    names = [element.name, *(other_names or [])]
    invention = describe_invention(element, title)
    records = [record for record in records if record.same_name or record.similar_meaning or record.match_kind in ("synonym", "lexical", "hybrid")]
    known_ids = {record.source_id for record in records}
    model = llm.with_structured_output(DefinitionSuggestions, include_raw=True)
    first_messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(build_request(element, title, records))]
    messages = first_messages

    best: DefinitionSuggestions | None = None
    problems: list[str] = []
    used_records = bool(records)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        hide_records = attempt == MAX_ATTEMPTS and any(COPIED in problem for problem in problems)
        if hide_records:
            messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(build_request(element, title, []))]
        answer = model.invoke(messages)
        output = answer["parsed"]
        if output is None:
            current = ["Cevap istenen biçime uymuyor."]
        else:
            cleaned = [s.model_copy(update={"text": tidy(s.text, names, invention)}) for s in output.suggestions]
            output = output.model_copy(update={"suggestions": cleaned})
            if hide_records:  # this answer cannot be based on records it did not see
                output = remove_invented_sources(output, set())
            current = find_problems(output, element, title, records)
            current += [f"{number}. öneride '{old}' yazılmış. Onun yerine '{new}' yaz." for number, s in enumerate(output.suggestions, start=1)
                        for old, new in (old_names or {}).items() if mentions(s.text, old) and not mentions(new, old)]
            if best is None or len(current) <= len(problems):
                best, problems, used_records = output, current, bool(records) and not hide_records
            if not current:
                break
        feedback = "Şu hataları düzelt ve üç öneriyi yeniden yaz:\n- " + "\n- ".join(current)
        # Plain text instead of the raw message: a function call without its reply is refused by cloud models.
        previous = output.model_dump_json() if output else "(geçersiz cevap)"
        messages = [*first_messages, AIMessage(previous), HumanMessage(feedback)]

    if best is None:
        raise ValueError(f"The model gave no valid answer in {MAX_ATTEMPTS} attempts.")
    best = remove_invented_sources(best, known_ids)
    *first, last = best.suggestions  # the last option is the most complete one
    last = last.model_copy(update={"text": add_at_least(last.text, element.name, describe_invention(element, title))})
    best = best.model_copy(update={"suggestions": [*first, last]})
    return DefinitionResult(best, records, attempt, problems, used_records)
