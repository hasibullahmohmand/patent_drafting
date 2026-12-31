"""Invention analysis agent: finds the technical elements in the text of an invention.

The two ways of reading complete each other:
1. whole text at once: good descriptions, but a small model forgets parts that are only
   mentioned to say where something else is
2. sentence by sentence: finds those parts, but also returns pieces of names

Code then corrects spelling ("flaş" -> "flanş"), merges "kanat" and "kanadın", removes pieces
of names, and the model describes only the parts that the first reading did not describe.
The evidence sentence is always taken from the text by code, so it can never be invented.
"""

import re
from collections.abc import Callable
from difflib import SequenceMatcher
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from packages.agents.critic import softened_forms
from packages.domain.schemas import ElementList, Schema, TechnicalElement
from packages.rag.corporate_search import normalize

MAX_ATTEMPTS = 2
CHUNK = 5000  # characters read at once; a long report does not fit into a local model
MAX_ABOUT = 8  # sentences shown to the model for one part
MIN_SPELLING = 0.85  # flaş/flanş is 0.89, kanal/kanat is 0.80
NOT_PARTS = {"yağ", "hava", "su", "metal", "basınç", "hız", "hareket", "uc",
             "hidrolik", "mekanik", "elektronik", "pnömatik", "manyetik", "otomatik", "silindirik"}  # never a name in the Excel file
NOT_PART_ENDING = re.compile(r"(\w+[dt][ae]ki|miktarı)$")  # "üzerindeki", "yakıt miktarı"
ORDINALS = ("birinci", "ikinci", "üçüncü", "dördüncü")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ])|\n+")
# plural, possessive and case endings: kapak -> kapakların, but not kanat -> kanatçık
ENDING = re.compile(r"(l[ae]r)?(s?[ıiuü])?(n?[ıiuü]n|[yn]?[aeıiuü]|n?[dt][ae]n?|n?[dt][ae]ki\w{0,3}|y?l[ae])?")

NAMES_PROMPT = """Verilen cümlede adı geçen bütün fiziksel parçaları listele.
Yalnızca bir parçanın yerini anlatmak için geçenleri de yaz.

Kurallar:
1. Adı cümlede geçtiği gibi, tekil ve yalın hâlde yaz. Eş anlamlısını yazma.
2. "birinci", "ikinci", "ana" gibi sözcükler adın parçasıdır.
3. Yağ, hava, açı, ağırlık, hareket gibi madde ve kavramlar parça değildir.
4. Parça yoksa boş liste döndür.

Örnek cümle: "Kapağın altındaki geri itme yayı, birinci pimi yuvaya doğru itiyor."
Örnek cevap: kapak, geri itme yayı, birinci pim, yuva"""

DESCRIBE_PROMPT = """Bir buluşun tek bir parçasını, yalnızca verilen cümlelere bakarak anlat.
- function: parçanın ne yaptığı veya ne işe yaradığı, bir cümle. Cümlelerde yazmıyorsa "belirtilmemiş" yaz.
- relations: parçanın nerede olduğu, neye bağlı olduğu. Yalnızca bu parça hakkında yaz. Yoksa boş liste.
- sentence: parçayı en iyi anlatan cümlenin numarası.
Cümlelerde olmayan bilgi ekleme."""

WHOLE_PROMPT = """Sen bir patent mühendisine yardım eden bir asistansın.
Numaralı cümlelerle anlatılan buluşun fiziksel parçalarını listele.

Her parça için:
- name: parçanın metindeki adı, yalın hâlde ve tekil (metinde "kapağın" yazıyorsa "kapak")
- function: parçanın bu buluşta ne yaptığı
- relations: parçanın nerede olduğu ve hangi parçalara bağlı olduğu, metinde yoksa boş liste
- sentence: parçayı en iyi anlatan cümlenin numarası

Kurallar:
1. Yalnızca metinde yazan bilgileri kullan, bilgi ekleme.
2. Metindeki adı kullan, eş anlamlısını yazma. "birinci" ve "ikinci" gibi sözcükler adın parçasıdır.
3. Her parçayı bir kez yaz.
4. Yağ, hava, ağırlık, hareket gibi madde ve kavramlar parça değildir."""


POSSESSIVE = re.compile(r"[^aeıioöuüy](ı|i|u|ü)(n\w*)?$|s(ı|i|u|ü)(n\w*)?$")


class PartNames(Schema):
    names: list[str] = Field(max_length=20)


class Description(Schema):
    function: str = Field(min_length=3, description="What the part does in this invention")
    relations: list[str] = Field(default_factory=list, description="Where it is and what it is connected to")
    sentence: int = Field(description="Number of the sentence that describes the part best")


class FoundElement(Description):
    name: str = Field(min_length=1, description="Name of the part as written in the text")


class FoundElements(Schema):
    elements: list[FoundElement] = Field(max_length=60)


@dataclass(frozen=True)
class InventionAnalysis:
    elements: list[TechnicalElement]
    not_in_text: list[str] = field(default_factory=list)  # names the model invented or changed
    not_a_part: list[str] = field(default_factory=list)  # pieces of names, two names read as one, materials

    @property
    def output(self) -> ElementList:
        return ElementList(elements=self.elements)


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_BREAK.split(text) if sentence.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


def is_form_of(base: str, word: str) -> bool:
    """'kanadın' is a form of 'kanat'; 'kanatçık' is another word."""
    if any(word.startswith(f) and ENDING.fullmatch(word[len(f) :]) for f in softened_forms(base)):
        return True
    stem = re.sub(r"s?[ıiuü]$", "", base)  # 'yüzeyi' in 'kontrol yüzeyi' -> 'kontrol yüzeyleri'
    rest = word[len(stem) :]
    return len(stem) > 2 and word.startswith(stem) and rest[:3] in ("lar", "ler") and bool(ENDING.fullmatch(rest))


def same_name(base: str, name: str) -> bool:
    first, second = words(base), words(name)
    return len(first) == len(second) and all(is_form_of(a, b) for a, b in zip(first, second))


def find_name(sentence_words: list[str], name: str) -> list[int]:
    """Positions in the sentence where the name starts, with or without Turkish suffixes."""
    wanted = words(name)
    starts = range(len(sentence_words) - len(wanted) + 1) if wanted else ()
    return [i for i in starts if all(is_form_of(w, sentence_words[i + n]) for n, w in enumerate(wanted))]


def mentions(sentence: str, name: str) -> bool:
    return bool(find_name(words(sentence), name))


def stems(word: str) -> list[str]:
    return [word[:n] for n in range(3, len(word) + 1) if ENDING.fullmatch(word[n:])]


def possible_names(sentences: list[str], longest: int = 3) -> list[str]:
    """Every group of words that could be a name, longest first: 'kilit pimi', 'kilit', 'pimi'."""
    groups = []
    for size in range(longest, 0, -1):
        for sentence in sentences:
            found = words(sentence)
            groups += [" ".join(found[i : i + size]) for i in range(len(found) - size + 1)]
    return [name for name in dict.fromkeys(groups) if not is_not_a_part(name)]


def correct_spelling(name: str, sentence: str) -> str | None:
    """The words of the sentence that the model probably meant, without the last suffix."""
    text, wanted = words(sentence), words(name)
    if not wanted:
        return None

    def forms(group: list[str]) -> list[str]:
        return [" ".join([*group[:-1], stem]) for stem in stems(group[-1])]

    options = [form for i in range(len(text) - len(wanted) + 1) for form in forms(text[i : i + len(wanted)])]
    score = {o: max((SequenceMatcher(None, w, o).ratio() for w in forms(wanted)), default=0) for o in options}
    full = " ".join(wanted)  # 'kutusu' is as close to 'kut' as to 'kutu' without its ending
    best = max(score, key=lambda o: (score[o], SequenceMatcher(None, full, o).ratio()), default=None)
    return best if best and score[best] >= MIN_SPELLING else None


def name_in_text(name: str, sentences: list[str]) -> str | None:
    """The name as the text has it: as it is, without extra words in front, or with its spelling corrected."""
    parts = words(name)
    tails = [" ".join(parts[n:]) for n in range(len(parts))]  # 'aparata bağlı aparat ağı' -> 'aparat ağı'
    exact = next((tail for tail in tails if any(mentions(s, tail) for s in sentences)), None)
    if exact and (exact == tails[0] or len(exact.split()) > 1):
        return exact
    corrected = (correct_spelling(name, sentence) for sentence in sentences)
    return next((c for c in corrected if c), exact)


def is_not_a_part(name: str) -> bool:
    return name in NOT_PARTS or bool(NOT_PART_ENDING.search(name))


def ask(llm: BaseChatModel, schema: type[Schema], prompt: str, request: str):
    model = llm.with_structured_output(schema, include_raw=True)
    for _ in range(MAX_ATTEMPTS):
        answer = model.invoke([SystemMessage(prompt), HumanMessage(request)])["parsed"]
        if answer is not None:
            return answer
    raise ValueError("The model gave no valid answer.")


def merge_names(names: list[str]) -> list[str]:
    """Keep one name per part, the shortest form: 'gövde', not 'gövdenin'."""
    given = sorted(dict.fromkeys(" ".join(words(n)) for n in names), key=len)
    kept: list[str] = []
    for name in given:
        if name and not any(same_name(base, name) for base in kept):
            kept.append(name)

    def with_possessive(name: str) -> str:  # 'merkez ağı' is the name, 'merkez ağ' only a cut form
        longer = [n for n in given if " " in name and re.fullmatch(re.escape(name) + "s?[ıiuü]", n)]
        return longer[0] if longer else name

    return [with_possessive(name) for name in kept]


def add_ordinals(names: list[str], sentences: list[str]) -> list[str]:
    """'bağlayıcı' written after 'ikinci' in the text is the part 'ikinci bağlayıcı'."""
    added = []
    for name in names:
        for sentence in map(words, sentences):
            for i in find_name(sentence, name):
                if i and sentence[i - 1] in ORDINALS and not name.startswith(ORDINALS):
                    added.append(f"{sentence[i - 1]} {name}")
    return merge_names([*names, *added])


def joined_names(names: list[str], sentences: list[str]) -> list[str]:
    """'Dişli pompadan uzanıyor' is about two parts, not about a 'dişli pompa'.

    A real compound has a possessive ending: 'kanat flanşı', 'kanat ağında'.
    """
    joined = []
    for name in names:
        parts = name.split()
        two = any({" ".join(parts[:n]), " ".join(parts[n:])} <= set(names) for n in range(1, len(parts)))
        lasts = [w[i + len(parts) - 1] for w in map(words, sentences) for i in find_name(w, name)]
        if two and not any(POSSESSIVE.search(last) for last in lasts):
            joined.append(name)
    return joined


def pieces(names: list[str], sentences: list[str]) -> list[str]:
    """Names that only repeat longer ones: 'ayar bölgesi' if the text always says 'birinci ayar bölgesi'.

    Also 'hattı' next to 'iletim hattı': a real part would also appear in another form ('kapıya', 'kapının').
    """
    result = [n for n in names if sum(other.endswith(f" {n}") for other in names) >= 2]
    for name in set(names) - set(result):
        longer = [other for other in names if len(other.split()) > len(name.split())]
        alone = False
        for sentence in map(words, sentences):
            covered = {i + n for other in longer for i in find_name(sentence, other) for n in range(len(other.split()))}
            left = [i for i in find_name(sentence, name) if i not in covered]
            if POSSESSIVE.search(name) and any(other.endswith(f" {name}") for other in longer):
                left = [i for i in left if " ".join(sentence[i : i + len(name.split())]) != name]
            alone = alone or bool(left)
        if not alone:
            result.append(name)
    return result


def numbered(sentences: list[str]) -> str:
    return "\n".join(f"{n}. {sentence}" for n, sentence in enumerate(sentences, start=1))


def chunks(sentences: list[str]) -> list[list[str]]:
    """Consecutive sentences, together at most CHUNK characters."""
    result: list[list[str]] = [[]]
    for sentence in sentences:
        if result[-1] and sum(map(len, result[-1])) + len(sentence) > CHUNK:
            result.append([])
        result[-1].append(sentence)
    return result


def to_element(name: str, item: Description, sentences: list[str]) -> TechnicalElement:
    """`sentences` all mention the part; the model's choice is used if it is one of them."""
    chosen = sentences[item.sentence - 1] if 0 < item.sentence <= len(sentences) else sentences[0]
    return TechnicalElement(name=name, function=item.function, relations=item.relations, evidence=chosen)


def read_whole_text(llm: BaseChatModel, text: str) -> InventionAnalysis:
    """First reading: one request for the whole text, or for every piece of a long text."""
    sentences = split_sentences(text)
    elements: dict[str, TechnicalElement] = {}
    not_in_text = []
    for group in chunks(sentences):
        for item in ask(llm, FoundElements, WHOLE_PROMPT, f"BULUŞ\n{numbered(group)}").elements:
            name = name_in_text(item.name, group)
            if name is None:
                not_in_text.append(item.name)
                continue
            about = [sentence for sentence in group if mentions(sentence, name)]
            chosen = group[item.sentence - 1] if 0 < item.sentence <= len(group) else ""
            number = about.index(chosen) + 1 if chosen in about else 0
            elements.setdefault(name, to_element(name, item.model_copy(update={"sentence": number}), about))
    return InventionAnalysis(list(elements.values()), list(dict.fromkeys(not_in_text)))


def read_sentences(
    llm: BaseChatModel, sentences: list[str], progress: Callable[[int, int], None] = lambda done, total: None
) -> tuple[list[str], list[str]]:
    """Second reading: (names in the text, names that are not in their sentence)."""
    found, not_in_text = [], []
    for number, sentence in enumerate(sentences):
        progress(number, len(sentences))
        for name in ask(llm, PartNames, NAMES_PROMPT, f"CÜMLE: {sentence}").names:
            corrected = name_in_text(name, [sentence])
            if corrected is None:
                not_in_text.append(name)
            else:
                found.append(corrected)
    return found, not_in_text


WHOLE = ("sistem", "düzenek", "mekanizma", "aparat", "cihaz", "tertibat", "yapı", "yapılanma")


def is_the_invention(name: str, title: str) -> bool:
    """'mekanizma' in 'Kapak kilitleme mekanizması' is the whole invention (1), not a part of it."""
    last = words(title)[-1:]
    return name in WHOLE and bool(last) and is_form_of(words(name)[0], last[0])


def describe_part(llm: BaseChatModel, name: str, sentences: list[str]) -> TechnicalElement:
    about = [sentence for sentence in sentences if mentions(sentence, name)][:MAX_ABOUT]
    item = ask(llm, Description, DESCRIBE_PROMPT, f"PARÇA: {name}\n\nCÜMLELER\n{numbered(about)}")
    return to_element(name, item, about)


def analyze_invention(
    llm: BaseChatModel, text: str, progress: Callable[[int, int], None] = lambda done, total: None, *,
    every_sentence: bool = True,
) -> InventionAnalysis:
    """Run the agent on the text of one invention.

    A small model forgets parts, so it also reads every sentence alone. A large model does not need that:
    in the trial it found 68 of 72 parts with one reading, the small one 53 with one and 67 with both.
    """
    sentences = split_sentences(text)
    first = read_whole_text(llm, text)
    found, not_in_text = read_sentences(llm, sentences, progress) if every_sentence else ([], [])

    names = add_ordinals(merge_names([e.name for e in first.elements] + found), sentences)
    joined = joined_names(names, sentences)
    names = [name for name in names if name not in joined]
    repeated = pieces(names, sentences)
    materials = [name for name in names if is_not_a_part(name)]
    names = [name for name in names if name not in repeated + materials]
    if not names:
        raise ValueError("No element of the invention was found in the text.")

    elements = []
    for name in names:
        described = next((e for e in first.elements if same_name(name, e.name)), None)
        if described is None:
            described = describe_part(llm, name, sentences)
        elements.append(described.model_copy(update={"name": name}))
    position = {e.name: next(i for i, s in enumerate(sentences) if mentions(s, e.name)) for e in elements}
    elements.sort(key=lambda e: position[e.name])  # in the order of the text
    return InventionAnalysis(elements, list(dict.fromkeys(first.not_in_text + not_in_text)), joined + repeated + materials)
