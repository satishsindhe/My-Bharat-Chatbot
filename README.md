# MY Bharat Q&A Assistant

Read [SETUP.md](SETUP.md) for installation, Windows commands, ingestion and model configuration.
Use [DEMO.md](DEMO.md) for a short walkthrough and pre-demo checks.

- MY Bharat uses both JSON knowledge files and an in-memory MiniLM + FAISS index.
- Set `ENABLE_DIGILOCKER=1` at startup to load `src_code/digi.csv` and enable portal selection.
- Public MY Bharat FAQ extraction includes Next.js hydration data with collapsed answers.
- Saved website content reloads into RAM at startup; no vector database server.
- MY Bharat answers use matched FAQs with official citations. Unverified questions get clarification or official support guidance.
- Maintained MY Bharat answers and question variants live in `data/mybharat-guided.json` and are loaded ahead of the public crawl snapshot.
- Portal selection and per-session follow-ups; shared REST and WebSocket response logic.
- Application/ticket status is outside this phase.

See [VALIDATION.md](VALIDATION.md) for test evidence and crawl coverage limitations.
Portal detection in Auto mode and DigiLocker retrieval use semantic search by default. TF-IDF is an optional preview.

## Question log

The chatbot appends one JSON record per chat message to `logs/chat-questions.jsonl`.
Each record includes the question, an anonymous session ID, the portal, and an
`answered` value of `yes` or `no` with an `outcome`. A browser reconnection
within the same chat keeps its log session ID. Common contact and credential
patterns are masked in question text. Set `QUESTION_LOG_PATH` to use a different file.

To review unanswered questions in PowerShell from the project folder, run:

```powershell
Get-Content -Encoding utf8 .\logs\chat-questions.jsonl |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object answered -eq 'no' |
    Select-Object session_id, question, outcome
```

Review `no_match` rows for missing knowledge or question variants. Other
outcomes identify causes such as a clarification request or unavailable account
status. Use reviewed questions to update `data/mybharat-guided.json`.

## External MY Bharat fallback

Set `MYBHARAT_EXTERNAL_USERNAME` and `MYBHARAT_EXTERNAL_PASSWORD` in the
server process environment to enable the Knowledge Assistant fallback. The
chatbot uses it for MY Bharat questions with no local match. It sends a
single question per request and displays the returned answer and relevant
citations. When the external assistant has no answer, the chatbot links to
official MY Bharat Support.
Questions that match the contact or credential masks stay local.

The server signs in at startup and renews the session in the background before
the ID token expires. `GET /health` reports `external_fallback` as `ready`,
`connecting`, or `disabled`.

The question log records successful external replies as `external_answer`.
These entries identify questions that received a reply but still lack a local
answer. The fallback uses the test widget's hosted Cognito sign-in flow and
chat endpoint.
