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

## MY Bharat query matching

The app checks original and spelling-corrected wording against the two
local knowledge files. For semantic lookup it combines candidates from both
forms, then uses the existing relevance models and checks for wording that
changes the question's scope. When a question has no clear match, the app
asks for clarification or links to the official MY Bharat support page.
