# Validation — 25 November 2026

## Source preservation

`src_code/digi.csv` is byte-for-byte identical to the copy in the supplied
`digi-chatbot(1).zip`, including line endings. SHA-256:

`d88d19d3b115ed89b670246afde1ce8679b45d24a7d7b293e3edb78d670dc660`

All 233 valid DigiLocker FAQs remain available. No scraped content was written to
the CSV. Hardcoded document-fetch/availability shortcuts were replaced by retrieval
from the canonical CSV so that MY Bharat questions cannot receive DigiLocker steps.
Both transport routes now use the same response pipeline.

## Live crawl

The supplied `data/mybharat.json` contains 359 records: 271 FAQ answers and 88 text
sections. The public FAQ hydration data contains 265 entries (263 unique question /
answer pairs); these were extracted in addition to homepage and programme content.
The FAQ page contributes 264 records including its general contact-help section.

The crawl report records 26 successful page responses (some contain no extractable
text), 10 failed/out-of-scope redirects, and 38 pending URLs. This is an initial,
bounded public-HTML crawl, not full coverage of every page, PDF, dynamic listing,
video, language or historical opportunity. A redirect normalization issue observed
in the initial crawl was corrected in the crawler. Pending/failed pages have not
been represented as successfully indexed. The separate FAQ-page extraction was
added to the report. The included snapshot retains this actual report.

Before expanding the crawl, review page usefulness and approved access. The
crawler consumes public HTML and public Next.js hydration JSON; it does not execute
site JavaScript, authenticate, submit forms or query undocumented private APIs.

## Tests

`python -m unittest discover -s tests -v`: 12 tests passed.

Coverage includes canonical CSV answers, portal separation, follow-up routing,
unknown questions, personal-status exclusion, missing website content, safe source
URLs, untrusted HTML escaping, failed-ingestion snapshot preservation, FAQ extraction
and Unicode length-prefixed Next.js data. The transport test checks REST and
WebSocket answer parity and [DONE] framing. Deterministic unit tests explicitly use
TF-IDF fixtures; they do not claim to test the semantic model.

The UI's inline JavaScript passed `node --check`. Visual browser interaction was
not tested.

## Actual semantic localhost smoke test

Started Uvicorn at 127.0.0.1:8010 with the actual downloaded all-MiniLM-L6-v2 model
and two independent in-memory FAISS IndexFlatIP indexes (384 dimensions).
`/health` confirmed 233 DigiLocker and 359 MY Bharat records, semantic backend and
RAM storage. HTML and CSS served successfully. HTTP and WebSocket Q&A checks passed.

- Exact DigiLocker FAQ returned its original CSV answer.
- Exact MY Bharat registration question returned a sourced official answer.
- “What can I do after registration?” returned the FAQ answer.
- “What is volunteering on MY Bharat?” retrieved the relevant FAQ (score ~0.750).
- “How do I create an account on MY Bharat?” retrieved registration guidance
  (score ~0.748), despite different wording.
- Personal application status returned the next-phase message.
- An unrelated geography question returned the unsupported-answer fallback.

`data/live-smoke-results.json` records this historical smoke test. The current
release answers MY Bharat questions from matched FAQs and approved question
variants. The regression suite checks clarification for ambiguous requests,
unverified claims and conflicting FAQs.

## Localhost access

The server was started and checked inside the execution workspace. That does not
start a process on the user's Windows machine or make that workspace loopback
address reachable from the user's browser. Use SETUP.md to start the downloaded
project on Windows. Model weights and virtual environments are not included in the
ZIP. MiniLM is downloaded on first startup, or use EMBEDDING_MODEL for a local copy.
