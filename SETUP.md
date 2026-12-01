# MY Bharat Q&A

By default, the app loads `data/mybharat.json` and `data/mybharat-guided.json`.
It uses all-MiniLM-L6-v2 embeddings and a FAISS index in RAM.

## Windows quick start

Extract this ZIP to a new folder first. Copy changed files into your repository only
after reviewing them. Keep your existing `src_code/digi.csv` and model files.

Open PowerShell:

```powershell
cd "E:\All Repos\digi-chatbot"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python src_code\main.py
```

Open http://localhost:8010. The chat opens in MY Bharat mode and reports the
status of both knowledge files. To enable DigiLocker again, set
`$env:ENABLE_DIGILOCKER = "1"` before starting the server. That mode also loads
`src_code/digi.csv` and displays the portal selector.

First startup downloads MiniLM unless you already have a local copy. Set a local
folder explicitly if your model is in a different location:

```powershell
$env:EMBEDDING_MODEL = "E:\All Repos\digi-chatbot\model\all-MiniLM-L6-v2"
python src_code\main.py
```

## MY Bharat content and updates

Use the site's approved access arrangement. The crawler checks robots.txt, stays
on mybharat.gov.in, requests only public HTML pages, limits depth/pages, waits at
least three seconds between requests, checks redirects and stops on rate limiting.
It excludes authentication, personal profiles, applications and tickets. PDFs,
JavaScript-only data, videos and all pagination combinations are not included.
A bounded crawl is not a guarantee of complete site coverage. Inspect crawl_report
in the JSON for failed/blocked/unvisited URLs before expanding coverage.

```powershell
python src_code\ingest_mybharat.py --max-pages 50 --max-depth 2
```

Restart the app afterwards to replace the in-memory MY Bharat index. The crawler
never modifies the DigiLocker CSV. A failed crawl with no content preserves the
previous snapshot. For partial crawls, review the report before deploying the new
snapshot; pages omitted in a partial snapshot are not retained automatically.

Alternatively, import approved downloaded HTML files:

```powershell
python src_code\ingest_mybharat.py --html-dir approved-pages
```

`approved-pages/manifest.json` must be a JSON array, for example:

```json
[{"file": "faqs.html", "url": "https://mybharat.gov.in/faqs"}]
```

## MY Bharat answers

MY Bharat returns stored answers with official citations. Both knowledge files
support exact FAQ wording, approved question variants, and common equivalent
phrases such as “How do I” and “How can we”. Matching preserves added conditions,
negation, quantities and word order apart from specific equivalent phrases.
Supported spelling corrections and follow-ups also work. Maintained answers in
`data/mybharat-guided.json` take precedence over duplicate crawled FAQs. Add a
variant only when the existing answer covers the entire question.

For other rewordings, semantic mode compares the question against FAQ wording
and aliases in both MY Bharat files using the local
`cross-encoder/quora-distilroberta-base` duplicate-question model. A close result
must also preserve key details such as the audience, dates, and conditions. For
close rewordings below the strongest match threshold, the local MS MARCO model
checks the question against the saved answer itself. Weak evidence or competing
answers trigger clarification. The models download on first use.
Set `MYBHARAT_FAQ_EQUIVALENCE_MODEL` to a local copy of the duplicate-question
model for offline use. `GET /health` reports
`mybharat_faq_equivalence_model` and `mybharat_faq_evidence_model`. Exact
wording and approved variants work when a model is unavailable and in TF-IDF
preview mode.

If the user’s intent is unclear or the FAQ does not cover the question, the chatbot
asks for specifics and points to MY Bharat Support. For current availability, it
points to the official portal. Answers reflect the saved sources, which are
refreshed through the snapshot update process. The server runs without generative
answering and reports `stored_answers` in `GET /health`.

## DigiLocker semantic reranking (optional)

Set `RERANKER_MODEL` to add a local CrossEncoder after semantic retrieval:

```powershell
$env:RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
python src_code\main.py
```

The first run downloads the model. You can supply a local model directory instead.
The CrossEncoder compares up to eight DigiLocker candidates. When it is the
default MS MARCO model, MY Bharat also uses that instance for its answer check.
In Auto mode, semantic retrieval also helps identify which portal the user may
mean.
Exact FAQ matches and policy guidance take priority. Retrieved DigiLocker answers
are checked for evidence about the subject and requested details, such as the
profile field being edited.
The recommended model also applies its own relevance score checks. If the model
fails to load or score a request, the semantic search and evidence check remain
available. Reranking is disabled by default and in TF-IDF preview mode.
Check `reranker_model` in `GET /health`; a null value means it is inactive.

## Lightweight preview (optional)

If you cannot install/download MiniLM, an explicit diagnostic mode is available:

```powershell
python -m pip install -r requirements-preview.txt
$env:EMBEDDING_BACKEND = "tfidf-preview"
python src_code\main.py
```

This uses TF-IDF keyword vectors, **not semantic embeddings**. It is not the default
and is never selected silently. Remove that environment variable to return to
MiniLM: `Remove-Item Env:EMBEDDING_BACKEND`.

## API and validation

`GET /health` reports source counts, active embedding backend, generation mode,
website snapshot timestamp and the original CSV SHA-256 when DigiLocker is
enabled. Under `mybharat_files`,
look for `loaded` and a positive FAQ count for both `mybharat.json` and
`mybharat-guided.json`. The chat displays a confirmation when both load. It
names any missing, invalid, empty or FAQ-free file, and the health check reports
`partial`. Available knowledge remains usable. Restart the server after editing
either file to load its latest contents.

`POST /chat` example body:

```json
{"text": "How do I register on MY Bharat?", "source": "mybharat", "session_id": "browser-1"}
```

Reuse the returned session_id for follow-ups. Use a new session_id to start a
new conversation. Replies contain response, source,
sources (citations), context and mode. The existing WebSocket text + [DONE]
protocol remains supported at `/ws?source=mybharat`.

The web chat remembers the conversation topic and up to six recent knowledge-based answers in server
memory, including across a brief connection drop. Clearing the chat, switching
portals or refreshing the page starts a new conversation. Memory expires after
30 minutes of inactivity or a server restart.

WebSocket clients can resume the same chat by sending
`{"type":"resume_chat","id":"<32 random lowercase hexadecimal characters>"}`
as their first frame on each connection, using the same portal and identifier.
That frame has no reply. Clients that send a question as their first frame
continue to use connection-scoped memory.

Run regression tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

These tests use isolated TF-IDF fixtures for deterministic routing, source
separation, CSV authority, source escaping and REST/WebSocket parity. Live semantic
smoke-test results are documented separately in VALIDATION.md.

This is a local Q&A prototype. It has no account authentication and no application
or ticket-status integration. Do not expose it as an authenticated citizen-data API.
