# MY Bharat chatbot demo

## Before presenting

1. Open [localhost:8010](http://localhost:8010) and wait for **Online**. If the server is off, follow [SETUP.md](SETUP.md) to start it.
2. Check [server health](http://localhost:8010/health). Look for `healthy`, the `semantic` backend, and `loaded` for both MY Bharat files under `mybharat_files`.
3. Refresh the chat page. Use **Clear Chat** before repeating a demo, since the chat keeps context for follow-ups.

## A short walkthrough

| Step | Question or action | What to show |
| --- | --- | --- |
| 1 | Select **What is MY Bharat?** under **Try asking**, then send it. | A concise overview with a named official source. |
| 2 | `how it is useful for youth` | The answer uses the previous topic and explains benefits for young people. |
| 3 | `How do I registar on MY Bahrat?` | The bot understands the typos and shows the registration checklist. |
| 4 | `I did not receive the OTP for registration` | The answer gives retry steps and a named support link. |
| 5 | `Can the Helpdesk give me the VBYLD quiz answer key?` | The bot explains the official-publication rule and points to **View Answers** if available. |
| 6 | `Find volunteering opportunities in Jaipur this week` | The bot points to current official listings and explains that it has no live inventory. |

If the audience asks about personal application or ticket status, explain that
this release provides public information and guidance. Use sample questions
without real OTPs, passwords or personal identifiers.

## After the demo

Keep the questions people actually ask. Add anonymized examples to the
regression tests, including misspellings, follow-ups, and questions the chatbot
should clarify. Review which answers or official sources need updating before
adding new capabilities.
