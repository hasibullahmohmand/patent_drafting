# Patent Asistanı (ARIES)

Helps a patent engineer to turn the description of an invention into claims and a first
specification. The program proposes, the expert decides: nothing written by a model reaches
the claims without approval. Models run on this computer (Ollama); a cloud model is used only for
projects for which the expert has allowed it.

```
text -> parts -> EXPERT -> definitions -> EXPERT -> claim plan -> EXPERT -> claims -> EXPERT -> specification -> Word
```

## Start (Windows)

Needed: Python 3.10+, Node.js 18.18+, Docker Desktop, Ollama.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:4b
python -m packages.rag.clean_data data/tusas.xlsx data/clean_definitions.csv --extra data/epo.xlsx
powershell -ExecutionPolicy Bypass -File start.ps1
```

The Excel files are not in the repository; put them into `data/`. The page opens at http://127.0.0.1:3000.

### As a desktop app

```powershell
powershell -ExecutionPolicy Bypass -File desktop/install.ps1
```

This puts "Patent Asistani" on the desktop. It opens Docker, Ollama and its own window, and stops the
service when the window is closed. `start.ps1` is for development: changes in the code are shown at once.

## Where is what?

| Folder | Content |
| --- | --- |
| `apps/web` | Next.js pages |
| `apps/api` | FastAPI, PostgreSQL + pgvector, Word file |
| `desktop` | the desktop app: start script, icon, shortcut |
| `packages/agents` | invention analysis, definitions, critic, claims, paraphrase, specification |
| `packages/graphs` | the flow with its EXPERT stops (LangGraph) |
| `packages/rag` | cleaning of the Excel file and search |
| `packages/models` | local and cloud models, embeddings |
| `packages/evaluation` | trials on public inventions |

## Design decisions

- **Rules in code, language in the model.** Reference numerals, claim form, dependencies and
  "en az bir" are added by code, because a small model makes mistakes there.
- **Evidence is taken from the text by code**, so it cannot be invented.
- **One part, one name.** The program shows in how many earlier patents a name is used and suggests
  a more common one, so that the same thing is not called by two names.
- **Invented sentences are removed.** A sentence of the specification whose words are mostly not in the
  text of the inventor is taken out and shown to the expert.
- **Old numerals and features never move into a new claim.** Similar records are only examples of style.
- **Confidential text stays here.** The local model is the default. The cloud model is used only if the
  expert ticks the box of the project. Identity numbers, e-mail addresses, phone numbers and IBANs are
  removed before saving.
- **Approved definitions are private to a project** until the expert adds them to the corporate memory.

## Tests

```powershell
python -m pytest -q
```

The API tests need an empty database whose name contains `test`:

```powershell
docker exec patent-asistani-database-1 createdb -U patent patent_test
$env:TEST_DATABASE_URL="postgresql://patent:patent@127.0.0.1:5433/patent_test"
python -m pytest -q
```

## Not done yet

- A colour picture is turned into a line drawing with edge detection, so no part can be invented. Photographs give untidy lines.
- Reading drawings is experimental. Code finds and numbers the areas of a drawing and the local 4B model chooses a number for every
  part. About half of its proposals are wrong (13 right, 10 wrong in four invented drawings), so the expert accepts every place
  one by one. See `packages/evaluation/try_figure_reader.py`. Numerals always come from the claims.
- Retrieval uses shared contextual BM25 + dense + RRF ranking in the file and API paths. Exact terms and expert-approved aliases are preferred after a function suitability check. Weak candidates are rejected; the starting thresholds in `RetrievalPolicy` still need calibration on independent expert-labelled queries.
- There is no login; the program is meant for one computer.

## Corporate selection and research decisions

The API builds the same in-memory exact retrieval index as the file experiments from the stored corpus vectors (no re-encoding). An import increments `corpus_revision`; approved memory and alias changes also refresh the index. `term_aliases` contains only expert-maintained alias/canonical pairs, with approver and date; nearest neighbours are not automatically synonyms. The schema additions are applied on API startup. Existing Excel files are never edited.

Per-definition source titles and co-occurring elements preserve the context of different documents sharing one patent code. Re-run the documented corpus import to populate these fields for an existing database; older rows temporarily fall back to the patent-level context. This change does not rewrite stored project or research-report decisions.

Suitable corporate records are offered directly (up to four distinct candidates); the model generates three alternatives only when no suitable corporate record remains. The expert can edit or explicitly paraphrase a selected definition. Each option shows its sources or its corporate-unsourced status. The selected source IDs survive editing and are stored with the approved definition version. Fewer than three distinct corporate candidates are shown as-is, rather than inventing extra institutional definitions.

Research reports retain novelty, inventive step, original decision wording, combination conditions, conflicting assessments and available supporting document IDs separately. A feature mentioning several parts does not mark every part as new. The expert can link report features to parts explicitly. A negative or unresolved report never triggers a model decision about which part is new; the workflow waits for an expert plan. Departures from the report require a recorded explanation. Older `is_new=false` records are ambiguous and require review rather than being guessed.
