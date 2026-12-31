"""Versioned prompt files: ``<name>.v<number>.md``.

A published version is never edited; a change is a new file. The newest version is used unless
``PATENT_PROMPT_<NAME>`` names another one, which is how two versions are compared.
"""

import hashlib
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_FOLDER = Path(__file__).parent
_FILE_RE = re.compile(r"^(?P<name>[a-z_]+)\.v(?P<version>\d+)\.md$")


@dataclass(frozen=True, slots=True)
class Prompt:
    name: str
    version: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.name}.v{self.version}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@cache
def _read(name: str, version: str) -> Prompt:
    path = _FOLDER / f"{name}.v{version}.md"
    return Prompt(name=name, version=version, text=path.read_text(encoding="utf-8").strip())


def prompt_versions(name: str) -> tuple[str, ...]:
    """Available versions of one prompt, oldest first."""
    found = (_FILE_RE.match(p.name) for p in _FOLDER.glob(f"{name}.v*.md"))
    return tuple(sorted((m["version"] for m in found if m), key=int))


def load_prompt(name: str, version: str | None = None) -> Prompt:
    versions = prompt_versions(name)
    if not versions:
        raise ValueError(f"No prompt file for '{name}'.")
    chosen = version or os.getenv(f"PATENT_PROMPT_{name.upper()}", "").strip().removeprefix("v")
    if chosen and chosen not in versions:
        raise ValueError(
            f"Prompt '{name}' has no version '{chosen}'. Available: {', '.join(versions)}"
        )
    return _read(name, chosen or versions[-1])
