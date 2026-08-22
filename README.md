# Clinical RAG Agent — Allergy & Immunology

A retrieval-augmented generation service that answers clinical questions
from a 53-document corpus of allergy/immunology guidelines and research
literature, with cited sources, session-based multi-turn memory, and a
FastAPI interface.

## Engineering deep dive: diagnosing a silent retrieval failure

**The symptom:** the agent correctly said "I do not know" for real
clinical questions — the kind of answer you'd expect it to be able to
give, since the relevant guideline was in the corpus. That's the
frustrating failure mode in RAG systems: no stack trace, no error, just
a wrong-feeling answer with no obvious cause.

**Building a diagnostic tool instead of guessing:** rather than tweaking
the prompt or the embedding model blind, I added a `debug_retrieve`
endpoint that runs retrieval only — no LLM call — and returns each
candidate chunk with its similarity score, source file, and full text.
This turns "the model is wrong somehow" into "here is exactly what the
model saw."

**What the evidence showed:** for the question *"What is the first-line
pharmacologic treatment for seasonal allergic rhinitis?"*, the top-ranked
retrieved chunks were:

1. A raw bibliography entry — a numbered list of citation records like
   `"279. Meltzer EO, Malmstrom K, Lu S, et al. ... J Allergy Clin
   Immunol. 2000;105:917-922."`
2. A bare section heading with no body text: `"Definition of uncontrolled
   allergic rhinitis"`
3. Another bibliography entry

Three of the top handful of chunks were structurally present in the PDF
but contentless for answering questions. The actual answer-bearing
passage — a paragraph discussing intranasal corticosteroids as
first-line therapy — was being retrieved, but ranked outside the top-k,
crowded out by noise.

**Why this is a non-obvious failure mode:** bibliography text is
*lexically* dense with exactly the terms a clinical question uses (drug
names, "allergic rhinitis," years, journal names), so it scores
deceptively high on embedding similarity despite carrying zero clinical
guidance. Short headings score artificially high too, since there's no
surrounding text to dilute the match. Neither of these is a bug in the
embedding model or a prompt issue — it's a chunking-quality problem that
only becomes visible when you inspect retrieval directly rather than
just reading final answers.

**The fix:** a content-level filter applied after chunking, using two
heuristics — chunks under 150 characters (catches bare headings/table
captions), and chunks matching a reference-list pattern (2+ instances of
`Year;Volume:Pages` citation formatting or numbered reference entries).
Both are dropped before they ever reach the FAISS index.

**Verification, not assumption:** after rebuilding the index, I re-ran
`debug_retrieve` on the same question and confirmed the similarity
scores changed (proving the index actually changed) and the top results
were now real prose, not bibliography noise. `/chat` on the same
question then answered correctly and citing a real source — without
needing any category filter as a workaround. I then verified multi-turn
session memory separately by asking a follow-up question ("How does
that specific dosage change if the patient weighs more than 30kg?")
that only makes sense with conversation context, and confirmed the
agent correctly resolved "that specific dosage" back to the epinephrine
dose from the prior turn and computed the weight-based threshold
correctly.

**Takeaway:** "the RAG pipeline works" isn't verifiable by reading
answers alone — confident-sounding wrong answers and confident-sounding
right answers look identical from the outside. Building a retrieval-only
debug path, and treating "it looks right" as a hypothesis to verify
rather than a conclusion, is what actually found and fixed this.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Note: `unstructured[pdf]` with `hi_res` strategy needs system dependencies
too — `poppler-utils` and `tesseract-ocr`. On macOS: `brew install poppler
tesseract`. On Ubuntu/WSL: `sudo apt install poppler-utils tesseract-ocr`.
On Windows, install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
and [poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/).

### Note: Tesseract path (Windows)

`rag_engine.py` adds a Tesseract install location to `PATH` at runtime,
since Tesseract isn't always picked up automatically on Windows even
after installing it. It's configurable via a `TESSERACT_PATH` env var
(see `.env.example`); if unset, it falls back to the common default
(`C:\Program Files\Tesseract-OCR`). If neither location is right for
your machine, set `TESSERACT_PATH` in your `.env` file. This is a no-op
on macOS/Linux — the check simply finds nothing there and skips it.

### Troubleshooting: `could not open faiss_cme_index\index.faiss for reading`

This means a previous rebuild got interrupted partway (e.g. by the
Windows delete error above) and left `faiss_cme_index` as an empty or
partial folder — present, but missing its actual index files.

Two fixes are now in place:
- `initialize()` checks for the real index files (`index.faiss`,
  `index.pkl`), not just that the folder exists. A broken folder is
  now detected and rebuilt automatically instead of crashing with this
  low-level faiss error.
- New builds save to a temporary folder first, then swap it into place
  only once complete — so a crash mid-save can no longer leave a
  half-written index behind.

If you hit this error with the old code, just delete the
`faiss_cme_index` folder manually and rebuild — it'll be self-healing
from here on.

### Troubleshooting: `[WinError 5] Access is denied` on rebuild

Windows sometimes holds a lock on the index folder briefly (antivirus
scanning it, or this same process not having released it yet). The
rebuild logic now retries deletion a few times with backoff and
explicitly drops the in-memory index reference first, which fixes this
in most cases.

If it still fails after retries, either:
- Close any File Explorer window open on the `faiss_cme_index` folder
- Briefly pause antivirus real-time scanning
- Manually delete the `faiss_cme_index` folder yourself, then call
  `/admin/rebuild` again (or run `python main.py` without `--rebuild`
  — it'll build fresh automatically since the folder won't exist)

### Troubleshooting: `No module named 'unstructured_inference'`

`hi_res` strategy uses a layout-detection model that lives in a separate
package. `requirements.txt` now includes `unstructured-inference` and
`onnxruntime` — reinstall with:

```bash
pip install -r requirements.txt
```

First run after this will download the layout model (small, one-time).
If it's still slow/flaky on your machine, `strategy="fast"` in
`load_and_tag_documents()` is a good fallback for iterating quickly —
just switch back to `hi_res` before your final portfolio demo, since
table-heavy clinical guidelines are exactly where it matters.

### Note: `HF_TOKEN` warning

The "unauthenticated requests to HF Hub" warning is harmless for this
project — it only affects download speed, not functionality. Ignore it,
or set a free `HF_TOKEN` env var if downloads feel slow.

Copy `.env.example` to `.env` and add your real Groq API key:

```bash
cp .env.example .env
```

## Before pushing to GitHub

- `.gitignore` excludes `.env` (your real API key), the `faiss_cme_index/`
  folders (large, regeneratable), and `data/guidelines/*.pdf` (source
  PDFs — some may be under journal copyright; don't commit them, note
  in your repo how to source them instead)
- `requirements.txt` pins `numpy<2.0.0` since `faiss-cpu==1.8.0` was
  built against the NumPy 1.x ABI and can break on a fresh install that
  pulls NumPy 2.x for an unrelated dependency
- Double check `git status` before your first commit — a `.env` file
  created before `.gitignore` existed can still get committed once and
  stay in history even after you add it to `.gitignore` later

## Project structure

- `rag_engine.py` — core RAG logic (index building, retrieval, the LLM
  chain). No printing or CLI/HTTP concerns — just a reusable `RAGEngine`
  class with `initialize()` and `ask()`.
- `main.py` — CLI entrypoint, for quick local testing. Thin wrapper
  around `RAGEngine`.
- `app.py` — FastAPI service, the deployable version. Same `RAGEngine`
  under the hood, exposed over HTTP.

## Usage — CLI

Put your PDFs in `data/guidelines/`, then run:

```bash
python main.py
```

First run builds the FAISS index (slow — hi_res parsing is thorough).
Later runs reuse the saved index automatically.

### Flags

- `--rebuild` — wipe and rebuild the index. **Use this whenever you add,
  remove, or change PDFs in `data/guidelines/`** — otherwise the old
  index just keeps getting reused silently.
- `--category guideline|cme_content|genetics|research_article` — restrict
  retrieval to one document type. Good for demoing filtered retrieval,
  e.g. `python main.py --category guideline` to only pull from official
  guideline documents.

## Usage — FastAPI service

Start the server:

```bash
uvicorn app:app --reload
```

The FAISS index is built/loaded **once at startup** (not per-request —
that would be far too slow), via a lifespan handler. Interactive API
docs are auto-generated at `http://127.0.0.1:8000/docs`.

### `GET /health`

Liveness check, returns `{"status": "ok"}`.

### `POST /chat`

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What are first-line treatments for allergic rhinitis?"}'
```

Response:

```json
{
  "answer": "First-line treatment includes... (Source: ...)",
  "sources": ["some-guideline.pdf"],
  "session_id": "3f1e2b7a-..."
}
```

Pass that `session_id` back in on your next call to get multi-turn
memory (same behavior as the CLI's conversation history, last 3 turns):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What about in children?", "session_id": "3f1e2b7a-..."}'
```

Optionally add `"category": "guideline"` to filter retrieval, same as
the CLI's `--category` flag.

**Note on session memory**: it's stored in an in-memory Python dict —
fine for a demo/portfolio service running as one process. It resets on
restart and won't work correctly if you ever run multiple worker
processes (each has its own copy). For anything beyond a demo, swap
`SESSION_STORE` in `app.py` for Redis or a database table.

### `POST /admin/rebuild`

```bash
curl -X POST http://127.0.0.1:8000/admin/rebuild
```

Rebuilds the FAISS index from whatever's currently in
`data/guidelines/`. **No authentication on this endpoint** — it's fine
for local demos, but add an API key check before deploying this
anywhere reachable by the public internet.

### `GET /admin/debug_retrieve`

When `/chat` answers "I do not know" and you think the answer *should*
be in your corpus, use this to see exactly what the vector store
retrieved — before the LLM ever sees it:

```bash
curl "http://127.0.0.1:8000/admin/debug_retrieve?question=What+is+the+first-line+pharmacologic+treatment+for+seasonal+allergic+rhinitis"
```

Returns each retrieved chunk's similarity score, source file, category,
and full text. Same thing is available as a CLI script:

```bash
python debug_retrieval.py "What is the first-line pharmacologic treatment for seasonal allergic rhinitis?"
```

**How to read the results:**
- If none of the returned chunks actually contain the answer → this is
  a **retrieval/chunking problem**. The fact exists in your PDFs
  somewhere, but either it got split away from its surrounding context
  during chunking, or the embedding model isn't matching your question's
  phrasing to the right passage (try rephrasing the question closer to
  how the guideline itself phrases it, as a test).
- If one or more chunks **do** contain the answer, but `/chat` still
  said "I do not know" → this is a **prompt problem**. The instruction
  `"strictly reply I do not know"` in `rag_engine.py`'s prompt template
  is likely being too conservative. Try loosening that language, or
  lowering `temperature` further isn't the fix here — it's the
  instruction wording itself.
- No auth on this endpoint either — same caveat as `/admin/rebuild`.

## What changed from the first draft

- **Junk filtering**: covers, editorial boards, CME calendars, tables of
  contents are skipped automatically (see `JUNK_PATTERNS` — extend it as
  you find more junk in your 57 files)
- **Category tagging**: each chunk gets a `category` metadata field based
  on filename, enabling filtered retrieval
- **`--rebuild` flag**: fixes the original bug where an existing index
  silently ignored new/changed PDFs
- **Env check**: fails fast with a clear message if `GROQ_API_KEY` is missing
- **Inline citations**: the prompt asks the model to cite `(Source:
  filename.pdf)` next to clinical facts, not just list sources after
- **Conversation memory**: keeps the last 3 Q&A turns and feeds them back
  in, so follow-up questions work ("what about in children?" after asking
  about adult dosing)
- **Model swap**: now uses `openai/gpt-oss-120b` on Groq (was
  `llama-3.3-70b-versatile`) — no requirements.txt change needed, both
  are served through the same `langchain-groq` package
- **FastAPI service**: RAG logic extracted into `rag_engine.py` and
  reused by both `main.py` (CLI) and `app.py` (HTTP service). The index
  now loads once at process startup instead of per-invocation, and
  `/chat` supports session-based multi-turn memory over HTTP.
- **Chunk-level content filtering** (fixes false "I do not know"
  answers caused by bibliography/heading chunk contamination — see the
  "Engineering deep dive" section above for the full debugging story).
  `load_and_tag_documents()` now drops chunks under 150 characters and
  chunks matching a reference-list heuristic before they reach the
  index. **You must run with `--rebuild` (CLI) or hit `POST
  /admin/rebuild` once to apply this to an existing index** — it only
  affects newly-built indexes, not one already saved to disk.

## Next steps to consider

- Add a short eval set (10-15 known Q&A pairs) to check retrieval quality
  objectively, especially once you compare `--category` filtered vs
  unfiltered results
- Log retrieved chunks + answers somewhere (even a JSONL file) so you can
  review failure cases later
- Add auth (even a simple API key header check) before deploying `app.py`
  anywhere public — `/admin/rebuild` in particular is wide open right now
- Swap `SESSION_STORE` for Redis if you want memory to survive restarts
  or work across multiple uvicorn workers
- Containerize with Docker and deploy to Render/Railway/HF Spaces for a
  live demo link — this is what turns "I wrote a FastAPI wrapper" into
  "here's a working API you can hit right now"
