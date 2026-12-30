# Patent Asistanı (ARIES)

Helps a patent engineer to turn the description of an invention into claims and a first
specification. The program proposes, the expert decides: nothing written by a model reaches
the claims without approval. Models run on this computer (Ollama).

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
ollama pull embeddinggemma-2:270m-q8_0-text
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
- **Confidential text stays here.** The API refuses cloud models; identity numbers, e-mail addresses,
  phone numbers and IBANs are removed before saving.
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

- Drawings are not read by a model. The expert places the numerals; they always come from the claims.
- There is no limit yet below which a similar record counts as "no corporate match".
- There is no login; the program is meant for one computer.
