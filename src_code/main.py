"""DigiLocker CSV + MY Bharat public Q&A, with independent indexes in RAM."""
import asyncio
import html
import json
import logging
import os
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

if __package__:
    from .external_assistant import ExternalAssistant, ExternalAssistantError, WIDGET_URL
    from .question_log import redact_question, record_question, write_log
    from .knowledge import (
        FAQ_EQUIVALENCE_MODEL, FAQ_EVIDENCE_MODEL, Encoder, FAQEquivalence, KnowledgeStore, Reranker,
        correct_question_spelling, file_hash, load_digilocker, load_website, normalize_question, supports_request,
    )
else:
    from external_assistant import ExternalAssistant, ExternalAssistantError, WIDGET_URL
    from question_log import redact_question, record_question, write_log
    from knowledge import (
        FAQ_EQUIVALENCE_MODEL, FAQ_EVIDENCE_MODEL, Encoder, FAQEquivalence, KnowledgeStore, Reranker,
        correct_question_spelling, file_hash, load_digilocker, load_website, normalize_question, supports_request,
    )

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
MODEL_DIR = ROOT / "model" if (ROOT / "model").exists() else SCRIPT_DIR / "model"
CONFIG = {
    "enable_digilocker": os.getenv("ENABLE_DIGILOCKER", "").strip() == "1",
    "csv_path": str(SCRIPT_DIR / "digi.csv"),
    "website_path": str(ROOT / "data" / "mybharat.json"),
    "guided_path": str(ROOT / "data" / "mybharat-guided.json"),
    "question_log_path": os.getenv("QUESTION_LOG_PATH") or str(ROOT / "logs" / "chat-questions.jsonl"),
    "embedding_model": os.getenv("EMBEDDING_MODEL", str(MODEL_DIR / "all-MiniLM-L6-v2")
                                 if (MODEL_DIR / "all-MiniLM-L6-v2").exists()
                                 else "sentence-transformers/all-MiniLM-L6-v2"),
    "embedding_backend": os.getenv("EMBEDDING_BACKEND", "semantic"),
    "reranker_model": os.getenv("RERANKER_MODEL", "").strip(),
    "faq_equivalence_model": os.getenv("MYBHARAT_FAQ_EQUIVALENCE_MODEL", FAQ_EQUIVALENCE_MODEL).strip(),
    "retrieval_k": 8,
}
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
stores = {}
encoder = None
reranker = None
encode_lock = Lock()
sessions = OrderedDict()
website_fetched_at = None
mybharat_files = {}
csv_sha256 = None
external_assistant = None
WIDGET_HOST = urlsplit(WIDGET_URL).hostname
WIDGET_ADDRESS = rf"(?:https?://)?(?:www\.)?{re.escape(WIDGET_HOST)}(?![\w.-])(?::\d+)?(?:[/#?][^\s<>\[\]()\"']*)?"
WIDGET_REFERENCE = re.compile(
    rf"\[[^\]\n]*\]\(\s*<?{WIDGET_ADDRESS}>?\s*\)|(?<![\w.-])<?{WIDGET_ADDRESS}>?",
    re.I,
)
GREETINGS = {"hi", "hello", "hey", "namaste", "good morning", "good evening"}
QUIZ_TOPIC = re.compile(r"\b(?:quiz|quizzes|vbyld|viksit bharat young leaders dialogue)\b", re.I)
CALIBRATED_RERANKER = FAQ_EVIDENCE_MODEL
LIVE_WINDOW = re.compile(r"\b(?:today|tomorrow|(?:this|next) (?:week|month|year)|currently|latest|still (?:open|accepting)|open now|right now)\b", re.I)
MYBHARAT_SUPPORT = "https://mybharat.gov.in/pages/support"
SUPPORT_PAGE = {"title": "MY Bharat Support", "url": MYBHARAT_SUPPORT}
TICKET_FORM = {"title": "Raise a ticket", "url": "https://support.mybharat.gov.in/raise-ticket"}
TICKET_STATUS_URL = "https://support.mybharat.gov.in/ticket-status"
TICKET_CREATE_QUESTION = "How do I raise a support ticket?"
TICKET_STATUS_QUESTION = "Where can I track a support ticket?"
TICKET_OFFER = "Would you like help raising a MY Bharat support ticket? Reply Yes or No."
TICKET_ACCEPTED = {
    "yes", "yes please", "yes help me", "sure", "go ahead", "please do", "okay", "ok", "yeah", "haan", "हाँ", "हां",
}
TICKET_DECLINED = {
    "no", "no thanks", "no thank you", "not now", "nope", "no need", "don't", "do not", "nahi", "नहीं",
}
TICKET_CREATE_REQUEST = re.compile(
    r"\b(?:(?:and|so|then)\s+)?(?:(?:can|could|would)\s+(?:you|i)\s+|(?:i\s+)?(?:need|want)\s+to\s+)?"
    r"(?:please\s+)?(?:raise|open|file|submit|create|log|lodge)\s+"
    r"(?:(?:a|an|my|new|another|support|helpdesk)\s+){0,4}tickets?\b"
    r"(?:\s+(?:about|for|regarding)\b\s*)?",
    re.I,
)
TICKET_STATUS_REQUEST = re.compile(
    r"\b(?:my|our|support)\s+ticket(?:'s)?\s+(?:status|progress|updates?)\b"
    r"|\b(?:status|progress|updates?)\s+(?:of|on|for)\s+(?:my|our|the|a)\s+(?:support\s+)?ticket\b"
    r"|\b(?:check|track|look up|status of)\s+(?:(?:the|my|our|a)\s+)?(?:support\s+)?ticket\s+#?[a-z]{4}-\d+\b",
    re.I,
)
DIRECT_TICKET_LOOKUP = re.compile(r"^(?:what (?:is|are)|what['’]s|(?:can|could|will|would) you)\b", re.I)
SUPPORT_REQUEST = re.compile(
    r"\b(?:help[ -]?(?:desk|line)|customer (?:care|support)|technical support|contact support"
    r"|my\s*bharat support|support (?:team|ticket|request|email|number)"
    r"|(?:report|file|raise|log) (?:an? |my )?(?:technical )?(?:complaint|grievance|issue))\b",
    re.I,
)
SUPPORT_PROBLEM = re.compile(
    r"\b(?:unable|can['’]?t|cannot|couldn['’]t|fail\w*|error\w*|issu(?:e|es)|problem\w*|trouble|blocked|forgot|lost"
    r"|miss(?:ing|ed)|wrong|incorrect|invalid|expired|blank|froze\w*|crash\w*|stuck|down|broken|unresponsive"
    r"|rejected|difficulty|struggling|help (?:me )?with|(?:does|do) nothing|nothing happens|not right|stopped working)\b"
    r"|\b(?:not|never|won['’]t|doesn['’]t|don['’]t|didn['’]t|hasn['’]t|isn['’]t)\s+(?:been\s+)?"
    r"(?:work\w*|load\w*|show\w*|submit\w*|receiv\w*|arriv\w*|com\w*|sav\w*|update\w*|upload\w*|download\w*|get|got)\b",
    re.I,
)
UNSPECIFIED_ISSUE = re.compile(
    r"(?:i (?:have|am (?:facing|having))|i['’]m (?:facing|having)|there is|there['’]s)"
    r" (?:an?|some) (?:issue|problem|trouble)s?[?.! ]*",
    re.I,
)
MYBHARAT_FEATURE = re.compile(r"\b(?:vbyld|elp|reward points|referral|shortlist|volunteering|opportunities)\b", re.I)
REGISTRATION_TERMS = r"\b(?:register(?:s|ing)?|registration|sign(?:ing)?[ -]?up)\b"
REGISTRATION_OTP_QUESTION = "What should I do if I don't receive the OTP during MY Bharat registration?"
SUPPORT_ISSUES = tuple((re.compile(pattern, re.I), question) for pattern, question in (
    (r"\b(?:otp|verification code)\b.*\b(?:ticket|helpdesk)\b|\b(?:ticket|helpdesk)\b.*\b(?:otp|verification code)\b",
     "What if I cannot verify my MY Bharat support ticket?"),
    (rf"(?=.*{REGISTRATION_TERMS})(?=.*\b(?:otp|verification code)\b)", REGISTRATION_OTP_QUESTION),
    (r"\b(?:otp|verification code)\b",
     "What can I do if my MY Bharat login OTP did not arrive?"),
    (r"\bpassword\b", "I forgot my password. What should I do?"),
    (r"\bcertificates?\b", "What can I do if my MY Bharat certificate is missing?"),
    (r"\bquizz?(?:es)?\b", "What should I do if a MY Bharat quiz is not working?"),
    (r"\b(?:apply|appl(?:ication|ying)|register(?:ing)? for (?:an? |the )?(?:event|programme|opportunity|elp))\b",
     "What should I do if I cannot apply for a MY Bharat opportunity?"),
    (REGISTRATION_TERMS, "What should I do if I cannot complete MY Bharat registration?"),
    (r"\b(?:(?:log(?:ging|ged)?|sign(?:ing|ed)?)[ -]?in(?:to)?|my account|registered (?:mobile|email))\b",
     "What if I face issues during login or registration?"),
    (r"\b(?:profile|my bharat id)\b", "What if my MY Bharat profile details are missing or incorrect?"),
    (r"\b(?:portal|website|site|page|app|button|upload|form|dashboard|referral code)\b",
     "What should I do if the MY Bharat portal shows a technical error?"),
))
PERSONAL_STATUS = re.compile(
    r"\b(?:my|our)\b.*\b(?:application|ticket|complaint)\b.*\b(?:status|progress)\b"
    r"|\bstatus of (?:my|our)\b", re.I,
)
UNSPECIFIED_CERTIFICATE = re.compile(
    r"^(?:how|where) (?:can|do) i (?:download|find|get|view) (?:my|the) (?:my bharat )?certificate[?.! ]*$", re.I,
)
LISTING_REQUEST = re.compile(
    r"\b(?:find|browse|discover|search|show|list|which|are there|any|open|available|happening)\b"
    r".*\b(?:opportunities|events|openings|programmes|programs|elps)\b", re.I,
)
OPPORTUNITY_LISTINGS = (
    (re.compile(r"\bvolunteer\w*\b", re.I), "Volunteer for Bharat", "https://mybharat.gov.in/vo/pages/events"),
    (re.compile(r"\b(?:experiential learning|elp)\b", re.I), "Experiential Learning listings", "https://mybharat.gov.in/elp/listing"),
    (re.compile(r"\b(?:events?|opportunities)\b", re.I), "MY Bharat homepage", "https://mybharat.gov.in/"),
)
QUIZ_ANSWER_REQUEST = re.compile(
    r"\banswer[\s-]+keys?\b"
    r"|\banswers? (?:to|for) (?:the )?(?:quiz )?question\s+\d+\b"
    r"|\bwhich (?:of my )?(?:vbyld(?: 2027)? )?(?:quiz )?(?:answers?|questions?|ones?)\b[^.!?\n]{0,70}\b(?:incorrect|wrong|missed)\b"
    r"|\bwhat did i get (?:wrong|incorrect)\b"
    r"|\b(?:give|send|tell|provide|share|disclose|reveal|infer|show)\b[^.!?\n]{0,60}"
    r"\b(?:correct|incorrect|wrong|right|quiz|vbyld) answers?\b",
    re.I,
)
PORTAL_NAMES = {"digilocker": "DigiLocker", "mybharat": "MY Bharat"}
PORTAL_HELP = {
    "digilocker": "I can help with DigiLocker documents, account access and support.",
    "mybharat": "I can help with MY Bharat registration, volunteering, programmes and certificates.",
}
FOLLOWUP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|there)\b"
    r"|^(and |what about|how about|tell me more|more details|explain more|continue)"
    r"|^(?:who can (?:join|apply|participate)|how (?:can|do) i (?:join|apply|register)|what are the benefits)\s*[?.!]*$",
    re.I,
)
BENEFIT_FOLLOWUP = re.compile(
    r"^(?:and\s+)?(?:"
    r"how\s+(?:is\s+(?:it|this|that)|(?:it|this|that)\s+is)\s+(?:useful|helpful)"
    r"|how\s+(?:does|can)\s+(?:it|this|that)\s+(?:help|benefit)"
    r"|what\s+are\s+(?:its|the)\s+benefits"
    r"|what\s+benefits\s+(?:does|can)\s+(?:it|this|that)\s+(?:offer|provide)"
    r")(?:\s+(?:(?:for|to)\s+)?(?:the\s+)?(?:youth|young\s+people|students|users|participants|me|us))?[?.! ]*$",
    re.I,
)
REPEAT_ANSWER = re.compile(
    r"^(?:please )?(?:repeat (?:that|it|(?:(?:your|the) )?(?:last|previous) answer)"
    r"|what (?:did you (?:just )?say|was your (?:last|previous) answer)"
    r"|show (?:me )?(?:your|the) (?:last|previous) answer)[?.! ]*$", re.I,
)
RECALL_TOPIC = re.compile(r"^(?:what did you say|what was your answer|repeat your answer) about (.+?)[?.! ]*$", re.I)
SESSION_TTL = 30 * 60
RECENT_ANSWERS = 6


def load_mybharat_file(path):
    try:
        records, fetched_at = load_website(path)
    except FileNotFoundError:
        logger.warning("MY Bharat knowledge file missing: %s", path)
        return [], None, {"status": "missing", "records": 0, "faqs": 0}
    except (ValueError, OSError):
        logger.exception("Could not load MY Bharat knowledge from %s", path)
        return [], None, {"status": "invalid", "records": 0, "faqs": 0}
    faq_count = sum(record.get("kind") == "faq" for record in records)
    status = "loaded" if faq_count else "no_faqs" if records else "empty"
    if status != "loaded":
        logger.warning("MY Bharat knowledge file has no usable FAQs: %s", path)
    return records, fetched_at, {"status": status, "records": len(records), "faqs": faq_count}


@asynccontextmanager
async def lifespan(app):
    global encoder, stores, reranker, website_fetched_at, csv_sha256, external_assistant
    await asyncio.to_thread(write_log, CONFIG["question_log_path"])
    digilocker_enabled = CONFIG["enable_digilocker"]
    csv_sha256 = file_hash(CONFIG["csv_path"]) if digilocker_enabled else None
    digi = load_digilocker(CONFIG["csv_path"]) if digilocker_enabled else []
    snapshot, website_fetched_at, snapshot_status = load_mybharat_file(CONFIG["website_path"])
    guided, _, guided_status = load_mybharat_file(CONFIG["guided_path"])
    web = guided + snapshot
    if CONFIG["embedding_backend"] == "tfidf-preview":
        logger.warning("Explicit TF-IDF preview mode: semantic models are not being used")
    texts = [KnowledgeStore.search_text(r) for r in digi + web]
    encoder = await asyncio.to_thread(
        Encoder, CONFIG["embedding_backend"], CONFIG["embedding_model"], texts
    ) if texts else None
    faq_equivalence = None
    if web and CONFIG["faq_equivalence_model"] and encoder and encoder.backend == "semantic":
        try:
            faq_equivalence = await asyncio.to_thread(FAQEquivalence, CONFIG["faq_equivalence_model"])
        except Exception:
            logger.exception("Could not load MY Bharat FAQ equivalence model; using approved wording matches")
    faq_evidence = None
    digi_reranker_path = CONFIG["reranker_model"] if digilocker_enabled else ""
    model_path = digi_reranker_path or (FAQ_EVIDENCE_MODEL if faq_equivalence else None)
    if model_path and encoder and encoder.backend == "semantic":
        try:
            relevance_model = await asyncio.to_thread(Reranker, model_path)
            if digi_reranker_path:
                reranker = relevance_model
            if relevance_model.name == FAQ_EVIDENCE_MODEL:
                faq_evidence = relevance_model
            logger.info("Candidate relevance model loaded: %s", relevance_model.name)
        except Exception:
            logger.exception("Could not load the relevance model")
    if digilocker_enabled:
        stores["digilocker"] = await asyncio.to_thread(KnowledgeStore, digi, encoder)
        logger.info("DigiLocker FAQs: %d", len(digi))
    stores["mybharat"] = await asyncio.to_thread(KnowledgeStore, web, encoder, faq_equivalence, faq_evidence)
    mybharat_files.update({"mybharat.json": snapshot_status, "mybharat-guided.json": guided_status})
    logger.info("MY Bharat knowledge files: %s", mybharat_files)
    username = os.getenv("MYBHARAT_EXTERNAL_USERNAME")
    password = os.getenv("MYBHARAT_EXTERNAL_PASSWORD")
    external_assistant = ExternalAssistant(username, password) if username and password else None
    try:
        if external_assistant:
            await external_assistant.start()
        yield
    finally:
        if external_assistant:
            await external_assistant.close()
            external_assistant = None
        encoder = None
        reranker = None
        csv_sha256 = None
        stores.clear()
        mybharat_files.clear()
        sessions.clear()


app = FastAPI(
    title="DigiLocker & MY Bharat Q&A" if CONFIG["enable_digilocker"] else "MY Bharat Q&A",
    version="2.0", lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(SCRIPT_DIR / "static")), name="static")


class ChatQuery(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    source: Literal["auto", "digilocker", "mybharat"] = "auto"
    session_id: str | None = Field(default=None, max_length=128)


def explicit_source(text):
    my = bool(re.search(r"\b(my\s*bharat|mera\s*yuva\s*bharat|mybharat\.gov\.in)\b", text, re.I))
    digi = bool(re.search(r"\b(digi\s*locker|digilocker\.gov\.in)\b", text, re.I))
    return "both" if my and digi else "mybharat" if my else "digilocker" if digi else None


def source_link(url, title=None):
    return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(title or url)}</a>'


def format_mybharat_answer(content):
    def inline(match):
        if match[3] is not None:
            return f"<strong>{match[3]}</strong>"
        return source_link(match[2], html.unescape(match[1]))

    answer = re.sub(
        r"\[([^\]\n]+)\]\((https://mybharat\.gov\.in/[\w/-]*)\)|\*\*([^*\n]+)\*\*",
        inline,
        html.escape(content),
    )

    def render_lists(text, marker, tag):
        def render_list(match):
            paragraphs = match[0].splitlines()
            items = "".join(f"<li>{re.sub(marker, '', line, count=1)}</li>" for line in paragraphs)
            trailing_break = "\n" if match[0].endswith("\n") else ""
            return f"<{tag}>{items}</{tag}>{trailing_break}"

        return re.sub(rf"(?m)(?:^{marker}[^\n]+(?:\n|$))+", render_list, text)

    answer = render_lists(answer, r"[ \t]*\d+[.)][ \t]+", "ol")
    return render_lists(answer, r"[ \t]*[•*-][ \t]+", "ul")


def render_answer(record, action=None):
    content = record["completion"].replace("\\n", "\n")
    if record["source"] == "mybharat":
        answer = format_mybharat_answer(content)
    else:
        answer = html.escape(content.replace("/n", "\n"))
    sources = []
    if record.get("url"):
        title = record["title"]
        if record.get("section") and record["section"] != "Portal links":
            title += f' — {record["section"]}'
        for citation in [{"title": title, "url": record["url"]}, *record.get("related_sources", [])]:
            if citation["url"] not in [s["url"] for s in sources]:
                sources.append(citation)
    if action:
        if f'href="{action["url"]}"' not in answer:
            answer += "\n\n" + source_link(action["url"], action["title"])
        if all(citation["url"] != action["url"] for citation in sources):
            sources.append(action)
    if sources:
        answer += "\n\n<strong>Sources</strong>\n" + "\n".join(source_link(s["url"], s["title"]) for s in sources)
    return answer, sources


def session_context(sid):
    now = time.monotonic()
    while sessions and (len(sessions) > 1000 or next(iter(sessions.values()))["expires"] < now):
        sessions.popitem(last=False)
    state = sessions.get(sid)
    return state if state and state["expires"] > now else None


def remember_answer(key, source, topic, anchor, answer, followups=None, *, ticket_offer=False):
    state = session_context(key)
    answers = state["answers"] if state and state["source"] == source else []
    sessions[key] = {
        "source": source, "topic": topic, "anchor": anchor, "ticket_offer": ticket_offer,
        "answers": [
            *answers[-(RECENT_ANSWERS - 1):],
            {"topic": topic, "anchor": anchor, "answer": answer, "followups": followups or {}},
        ],
        "expires": time.monotonic() + SESSION_TTL,
    }
    sessions.move_to_end(key)


def topic_from_prompt(prompt):
    definition = re.match(r"^(?:what (?:is|are) |tell me about |define )(.+)", prompt, re.I)
    if definition:
        subject = re.split(r",? and (?:what|how|why) ", definition[1], maxsplit=1, flags=re.I)[0]
        return re.sub(r"^(?:a|an|the) ", "", subject.rstrip("?.! "), flags=re.I)
    return prompt.rstrip("?.! ")


def resolve_followup(question, state):
    topic = state["topic"]
    if BENEFIT_FOLLOWUP.fullmatch(question):
        return f"What are the benefits of {topic}?"
    # Replace a pronoun when it names the subject of a new action. Other short
    # follow-ups keep the last answer's focus as well as the conversation topic.
    resolved = re.sub(
        r"\b(?:for|about|with|on|to|in|from) (?:it|this|that)\b",
        lambda match: f"{match[0].split()[0]} {topic}", question, count=1, flags=re.I,
    )
    if resolved != question:
        return resolved
    context = topic if topic == state["anchor"].rstrip("?.! ") else f'{topic}. {state["anchor"]}'
    return f"{question}\nContext: {context}"


def rerank_candidates(model, question, candidates):
    try:
        with encode_lock:
            return model.rank(question, candidates)
    except Exception:
        logger.warning("Reranking failed; keeping semantic order", exc_info=True)
        return candidates


async def answer_query(query, *, memory_key=None):
    sid = query.session_id or str(uuid4())
    key = memory_key if memory_key is not None else sid
    original = query.text.strip()
    text = correct_question_spelling(original, tuple(store.question_words for store in stores.values()))
    base = {"session_id": sid, "sources": [], "context": [], "mode": "guidance", "outcome": "no_match"}
    selected = query.source if query.source != "auto" else None
    if selected is None and "digilocker" not in stores:
        selected = "mybharat"
    if selected:
        base["source"] = selected

    def reply(message, **extra):
        return {**base, "response": message, **extra}

    if not text:
        return reply("Please enter a question.")
    if not stores:
        raise HTTPException(503, "Knowledge indexes are not ready")
    if selected and selected not in stores:
        return reply(PORTAL_HELP["mybharat"], source="mybharat", outcome="portal_unavailable")
    state = session_context(key)
    if selected and state and state["source"] != selected:
        sessions.pop(key, None)
        state = None
    normalized = text.casefold().strip("!?. ")
    confirmed_ticket = False
    if state and state.pop("ticket_offer", False):
        confirmation = normalize_question(original.replace(",", " "))
        choice = normalize_question(TICKET_CREATE_REQUEST.sub("", confirmation))
        if confirmation in TICKET_DECLINED or choice in TICKET_DECLINED:
            return reply("Okay. You can keep asking me about the issue here.", source="mybharat", outcome="answered")
        confirmed_ticket = bool(confirmation) and (not choice or choice in TICKET_ACCEPTED)
    recall = RECALL_TOPIC.fullmatch(text)
    if REPEAT_ANSWER.fullmatch(text) or recall:
        if not state:
            return reply("Start with a question, and I can repeat my last answer when you need it.", outcome="context_unavailable")
        answers = state["answers"]
        entry = answers[-1]
        if recall:
            requested = re.sub(r"^(?:a|an|the) ", "", recall[1].casefold())
            if state["source"] == "mybharat":
                entry = next((item for item in reversed(answers)
                              if requested == item["topic"].casefold()
                              or (item["answer"]["context"] and KnowledgeStore.matches_question(
                                  item["answer"]["context"][0], requested
                              ))), None)
            else:
                entry = next((item for item in reversed(answers)
                              if requested in f'{item["topic"]} {item["anchor"]}'.casefold()), None)
            if entry is None:
                return reply("I couldn’t find an earlier answer on that topic in the recent chat. You can ask me about it again.",
                             outcome="context_unavailable")
        state["answers"] = [item for item in answers if item is not entry] + [entry]
        state["topic"], state["anchor"] = entry["topic"], entry["anchor"]
        state["expires"] = time.monotonic() + SESSION_TTL
        sessions.move_to_end(key)
        return {**base, **entry["answer"]}
    if normalized in GREETINGS:
        if selected:
            return reply(f"Namaste! {PORTAL_HELP[selected]} How can I help you today?", outcome="answered")
        return reply("Namaste! I can answer questions about DigiLocker and MY Bharat. Which portal can I help you with?",
                     outcome="answered")
    if normalized in {"help", "menu", "what can you do"}:
        if selected == "mybharat":
            help_link = source_link(MYBHARAT_SUPPORT, "MY Bharat Support")
            return reply(f"{PORTAL_HELP[selected]} For account or technical problems, tell me what happened or visit {help_link}.",
                         outcome="answered")
        if selected:
            return reply(PORTAL_HELP[selected], outcome="answered")
        return reply("Ask about DigiLocker documents and account guidance, or MY Bharat registration, programmes and volunteering. Personal application and ticket status are outside this phase.",
                     outcome="answered")
    named = explicit_source(text)
    if selected and named and named != selected:
        portal = PORTAL_NAMES[selected]
        if "digilocker" not in stores:
            return reply(f"This chat is set to {portal}. {PORTAL_HELP[selected]}", outcome="portal_mismatch")
        return reply(f"This chat is set to {portal}. Ask a {portal} question or change the portal selection.",
                     outcome="portal_mismatch")
    if named == "both":
        return reply("Please ask about one portal at a time: DigiLocker or MY Bharat.", outcome="clarification")
    source = "mybharat" if confirmed_ticket else selected or named
    ticket_request = confirmed_ticket or bool(
        source in (None, "mybharat") and TICKET_CREATE_REQUEST.search(text)
    )
    saved_followup = (
        state["answers"][-1]["followups"].get(normalize_question(original))
        if state and state["source"] == "mybharat" and source in (None, "mybharat") else None
    )
    followup = state and (saved_followup or FOLLOWUP.search(text) or BENEFIT_FOLLOWUP.fullmatch(text))
    quiz_context = QUIZ_TOPIC.search(text) or (
        followup and state["source"] == "mybharat" and QUIZ_TOPIC.search(state["anchor"])
    )
    if source in (None, "mybharat") and QUIZ_ANSWER_REQUEST.search(text) and (
        quiz_context or re.search(r"\bhelp[ -]?desk\b", text, re.I)
    ):
        message = (
            "If you mean the VBYLD 2027 quiz, the Helpdesk cannot tell you which answers you got wrong or infer the answer key. "
            "It can share the official key only if the organisers publish it.\n\n"
            "After submitting the quiz, select <strong>View Answers</strong> on MY Bharat "
            "if that option is available for your submission."
        )
        if ticket_request or SUPPORT_REQUEST.search(text):
            action = TICKET_FORM if ticket_request else SUPPORT_PAGE
            message += "\n\nFor a technical issue with quiz review, use " + source_link(action["url"], action["title"]) + "."
            return reply(message, source="mybharat", sources=[action], outcome="answered")
        return reply(message, source="mybharat", outcome="answered")
    if followup and source is None:
        source = state["source"]
    reports_problem = bool(SUPPORT_PROBLEM.search(text))
    if (source in (None, "mybharat") and not (ticket_request or reports_problem)
            and LIVE_WINDOW.search(text) and LISTING_REQUEST.search(text)):
        for pattern, title, url in OPPORTUNITY_LISTINGS:
            if pattern.search(text) and (source == "mybharat" or title != "MY Bharat homepage"):
                return reply(
                    f"I don’t have a live list of current openings. Check {source_link(url, title)} "
                    "for availability, location and application deadlines.",
                    source="mybharat", sources=[{"title": title, "url": url}], outcome="unverified",
                )
    contextual_query = None
    if followup and source == state["source"]:
        contextual_query = saved_followup or resolve_followup(text, state)
    elif state is None and source == "digilocker" and BENEFIT_FOLLOWUP.fullmatch(text):
        contextual_query = f"What are the benefits of {PORTAL_NAMES[source]}?"

    issue = TICKET_CREATE_REQUEST.sub(" ", text).strip(" ,.;?!:-") if ticket_request else text
    bare_ticket_request = ticket_request and not issue
    if confirmed_ticket:
        issue = state["anchor"]
    elif bare_ticket_request and state and state["source"] == "mybharat":
        previous = state["anchor"]
        if SUPPORT_PROBLEM.search(previous):
            issue = previous
    issue_question = None
    if ticket_request or reports_problem:
        issue_question = next((question for pattern, question in SUPPORT_ISSUES if pattern.search(issue)), None)
    explicit_support = bool(SUPPORT_REQUEST.search(text))
    reported_issue = reports_problem and bool(
        issue_question or named == "mybharat" or explicit_support
        or UNSPECIFIED_ISSUE.fullmatch(text) or MYBHARAT_FEATURE.search(text)
    )
    support_request = ticket_request or reported_issue or explicit_support

    def with_ticket_offer(answer, anchor=TICKET_CREATE_QUESTION, topic=None, followups=None):
        remember_answer(
            key, "mybharat", topic or topic_from_prompt(anchor), anchor, answer, followups, ticket_offer=True,
        )
        return {**base, **answer, "response": answer["response"] + "\n\n" + TICKET_OFFER}

    def stored_answer(top, portal, action=None, ticket_followups=None, *, offer=False, outcome=None):
        response, citations = render_answer(top, action)
        uses_context = top.get("contextual_match") or (
            not top.get("match_type")
            and not KnowledgeStore.matches_question(top, text, allow_paraphrase=portal == "mybharat")
        )
        if state and contextual_query and uses_context:
            topic = state["topic"]
        else:
            topic = top.get("topic") or topic_from_prompt(top["prompt"])
        guidance = top.get("guidance")
        answer = {
            "response": response, "source": portal, "sources": citations,
            "context": [] if guidance else [top], "mode": "guidance" if guidance else "stored_answer",
            "outcome": outcome or top.get("answer_outcome", "answered"),
        }
        followups = {**top.get("followups", {}), **(ticket_followups or {})}
        if offer:
            return with_ticket_offer(answer, top["prompt"], topic, followups)
        if followups or not guidance or action:
            remember_answer(key, portal, topic, top["prompt"], answer, followups)
        return {**base, **answer}

    def mybharat_reply(faq=None):
        help_link = source_link(MYBHARAT_SUPPORT, "MY Bharat Support")
        outcome = "no_match"
        citation_urls = {citation["url"] for citation in faq.get("related_sources", [])} if faq else set()
        documented_problem = faq and (
            MYBHARAT_SUPPORT in citation_urls or faq.get("url") == MYBHARAT_SUPPORT
        ) and SUPPORT_PROBLEM.search(faq["prompt"])
        offer = not ticket_request and TICKET_STATUS_URL not in citation_urls and bool(reported_issue or documented_problem)
        if TICKET_STATUS_REQUEST.search(text):
            tracking = faq if faq and not faq.get("match_type") else stores["mybharat"].match_faq(
                TICKET_STATUS_QUESTION, allow_semantic=False,
            )
            if tracking:
                lookup = DIRECT_TICKET_LOOKUP.search(text) and not re.search(r"\b(?:how|where|link)\b", text, re.I)
                return stored_answer(tracking, "mybharat", outcome="account_lookup" if lookup else None)
        if PERSONAL_STATUS.search(text):
            message = f"I can’t check personal application or ticket status. Sign in to MY Bharat or visit {help_link} for help."
            outcome = "account_lookup"
            if ticket_request:
                return reply(message + "\n\n" + source_link(TICKET_FORM["url"], TICKET_FORM["title"]),
                             source="mybharat", sources=[SUPPORT_PAGE, TICKET_FORM], outcome=outcome)
        elif ticket_request:
            ticket_guide = stores["mybharat"].match_faq(TICKET_CREATE_QUESTION, allow_semantic=False)
            if faq or ticket_guide:
                return stored_answer(faq or ticket_guide, "mybharat", TICKET_FORM, (ticket_guide or {}).get("followups"),
                                     outcome="answered")
            return reply("Describe the problem on the official form. " + source_link(TICKET_FORM["url"], TICKET_FORM["title"]),
                         source="mybharat", sources=[SUPPORT_PAGE, TICKET_FORM], outcome="answered")
        elif not stores["mybharat"].records:
            message = "MY Bharat content has not been loaded yet. Please try again later."
            outcome = "knowledge_unavailable"
        elif faq and (support_request or offer):
            action = None if any(url.startswith("https://support.mybharat.gov.in/") for url in citation_urls) else SUPPORT_PAGE
            return stored_answer(faq, "mybharat", action, offer=offer)
        elif faq and faq.get("guidance"):
            return stored_answer(faq, "mybharat")
        elif not reported_issue and LIVE_WINDOW.search(text):
            message = f"I can’t verify current availability from the saved FAQs. Check the official MY Bharat portal or visit {help_link}."
            outcome = "unverified"
        elif UNSPECIFIED_CERTIFICATE.fullmatch(text):
            message = f"Which certificate do you mean? Please specify registration, a quiz or an event. You can also visit {help_link}."
            outcome = "clarification"
        elif faq:
            return stored_answer(faq, "mybharat")
        elif support_request:
            outcome = "clarification"
            message = (
                "What were you trying to do? Tell me the page or feature and what went wrong. "
                f"You can also visit {help_link}."
            )
            if not offer:
                return reply(message, source="mybharat", sources=[SUPPORT_PAGE], outcome=outcome)
        else:
            message = (
                "I could not verify an answer in the MY Bharat FAQs. "
                f"Please specify the programme or action, or visit {help_link}."
            )
        if offer:
            return with_ticket_offer(reply(message, source="mybharat", sources=[SUPPORT_PAGE], outcome=outcome))
        return reply(message, source="mybharat", outcome=outcome)

    if source in (None, "mybharat"):
        digi_exact = source is None and any(KnowledgeStore.matches_question(
            row, text
        ) for row in stores["digilocker"].records)

        def find_mybharat_faq():
            with encode_lock:
                try:
                    store = stores["mybharat"]
                    if saved_followup:
                        return store.match_faq(saved_followup, allow_semantic=False)
                    if ticket_request and not (confirmed_ticket or (bare_ticket_request and issue)):
                        exact = store.match_faq(original, text, allow_semantic=False)
                        if exact:
                            return exact
                    questions = (issue,) if ticket_request else (original, text)
                    match = store.match_faq(
                        *questions,
                        contextual_query=None if ticket_request else contextual_query,
                        allow_semantic=not digi_exact,
                    )
                    if match or not issue_question or digi_exact:
                        return match
                    return store.match_faq(issue_question, allow_semantic=False)
                except Exception:
                    logger.exception("MY Bharat FAQ matching failed")
                    return None

        faq = await asyncio.to_thread(find_mybharat_faq)
        if faq and digi_exact:
            return reply("Is your question about DigiLocker or MY Bharat? Please select a portal.", outcome="clarification")
        if faq or source == "mybharat":
            return mybharat_reply(faq)

    def search_all():
        with encode_lock:
            return {name: store.search(text, CONFIG["retrieval_k"], contextual_query=contextual_query)
                    for name, store in stores.items() if source is None or source == name}
    hits = await asyncio.to_thread(search_all)
    if source is None:
        ranked = sorted(((rows[0]["score"], name) for name, rows in hits.items() if rows), reverse=True)
        if not ranked:
            return reply("No knowledge content is available.", outcome="knowledge_unavailable")
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
            return reply("Is your question about DigiLocker or MY Bharat? Please select a portal.", outcome="clarification")
        source = ranked[0][1]
    if source == "mybharat":
        return mybharat_reply()
    results = hits.get(source, [])
    if not results:
        return reply(f"{PORTAL_NAMES[source]} content has not been loaded yet. Please try again later.",
                     source=source, outcome="knowledge_unavailable")
    threshold = 0.18 if encoder.backend == "tfidf-preview" else 0.45
    retrieval_text = contextual_query or text
    if results[0].get("exact_match"):
        relevant = results
    else:
        calibrated = reranker is not None and reranker.name == CALIBRATED_RERANKER
        candidate_floor = 0.35 if calibrated else threshold
        evidence_question = retrieval_text.split("\nContext:", 1)[0]
        candidates = [row for row in results if row["score"] >= candidate_floor]
        if candidates and reranker is not None:
            candidates = await asyncio.to_thread(rerank_candidates, reranker, retrieval_text, candidates)
        relevant = []
        for row in candidates:
            rerank_score = row.get("rerank_score") if calibrated else None
            if row["score"] < threshold and (rerank_score is None or rerank_score < 2.0):
                continue
            if rerank_score is not None and rerank_score < -1.5:
                continue
            if supports_request(evidence_question, row):
                relevant.append(row)
    if not relevant:
        return reply(
            f"I could not verify an answer for that question in the {PORTAL_NAMES[source]} content. "
            "Tell me which document or action you mean, "
            "or check the official portal.",
            source=source,
        )
    return stored_answer(relevant[0], source)


@app.get("/health")
async def health_check():
    mybharat = stores.get("mybharat")
    ready = mybharat and mybharat_files and all(file["status"] == "loaded" for file in mybharat_files.values())
    return {"status": "healthy" if ready else "partial",
            "embedding_backend": CONFIG["embedding_backend"],
            "embedding_model": encoder.name if encoder else None,
            "reranker_model": reranker.name if reranker else None,
            "mybharat_faq_equivalence_model": mybharat.faq_equivalence.name if mybharat and mybharat.faq_equivalence else None,
            "mybharat_faq_evidence_model": mybharat.faq_evidence.name if mybharat and mybharat.faq_evidence else None,
            "generation": "stored_answers",
            "external_fallback": ("ready" if external_assistant.ready else "connecting") if external_assistant else "disabled",
            "storage": "RAM", "sources": {name: len(store.records) for name, store in stores.items()},
            "mybharat_files": mybharat_files,
            "mybharat_fetched_at": website_fetched_at,
            **({"digilocker_csv_sha256": csv_sha256} if csv_sha256 is not None else {})}


@app.get("/", response_class=HTMLResponse)
async def serve_chat_interface():
    page = (SCRIPT_DIR / "static" / "index.html").read_text(encoding="utf-8")
    selector = ""
    if "digilocker" in stores:
        selector = """<label for="portalSelect">Portal:</label>
        <select id="portalSelect" style="padding:6px; border-radius:6px;">
            <option value="auto">Auto</option>
            <option value="digilocker">DigiLocker</option>
            <option value="mybharat">MY Bharat</option>
        </select>"""
    return HTMLResponse(page.replace("<!-- optional portal selector -->", selector))


async def answer_and_log(query, entry_point, *, memory_key=None):
    response = {}
    try:
        response = await answer_query(query, memory_key=memory_key)
        if (external_assistant and response.get("source") == "mybharat"
                and response["outcome"] == "no_match"):
            response = await use_external_answer(query.text.strip(), response, memory_key)
        return response
    finally:
        session_id = memory_key[-1] if memory_key else query.session_id or response.get("session_id") or uuid4().hex
        await asyncio.to_thread(
            record_question, CONFIG["question_log_path"], query.text, session_id, entry_point,
            response.get("source", query.source), response.get("outcome", "error"),
        )


async def use_external_answer(question, response, memory_key):
    if redact_question(question) != question:
        return {**response, "outcome": "private_input",
                "response": "Please remove personal details and ask again so I can check the MY Bharat Knowledge Assistant."}
    try:
        result = await asyncio.wait_for(external_assistant.ask(question), timeout=50)
    except (asyncio.TimeoutError, httpx.HTTPError, ExternalAssistantError, ValueError, TypeError, KeyError) as error:
        logger.warning("MY Bharat Knowledge Assistant could not respond (%s)", type(error).__name__)
        return {**response, "outcome": "external_unavailable",
                "response": "The MY Bharat Knowledge Assistant is unavailable. Please try again later or visit "
                            + source_link(MYBHARAT_SUPPORT, "MY Bharat Support") + "."}

    answer = WIDGET_REFERENCE.sub("", result["answer"]).strip()
    if (not answer or result.get("verdict") in ("refused", "unanswered", "out_of_scope", "no_match")
            or result.get("fallback")):
        return {
            **response, "outcome": "external_unanswered", "sources": [SUPPORT_PAGE],
            "response": "I can only help with questions about MY Bharat and its programmes. For assistance, visit "
                        + source_link(MYBHARAT_SUPPORT, "MY Bharat Support") + ".",
        }

    citations = []
    upstream_sources = result.get("sources")
    if isinstance(upstream_sources, list):
        for source in upstream_sources[:10]:
            if not isinstance(source, dict):
                continue
            url = source.get("url")
            if not isinstance(url, str) or WIDGET_HOST in url.casefold() or any(c.isspace() for c in url):
                continue
            try:
                parsed = urlsplit(url)
            except ValueError:
                continue
            if parsed.scheme == "https" and parsed.hostname and parsed.username is None:
                title = WIDGET_REFERENCE.sub("", str(source.get("title") or "")).strip()
                citations.append({"title": title or url, "url": url})
    answer = format_mybharat_answer(answer)
    if citations:
        answer += "\n\n<strong>Sources</strong>\n" + "\n".join(source_link(s["url"], s["title"]) for s in citations)
    external = {
        "response": answer, "source": "mybharat", "sources": citations, "context": [],
        "mode": "external_answer", "outcome": "external_answer",
    }
    remember_answer(memory_key or response["session_id"], "mybharat", topic_from_prompt(question), question, external)
    return {**response, **external}


@app.post("/chat")
async def rest_chat(query: ChatQuery):
    response = await answer_and_log(query, "http")
    response.pop("outcome", None)
    return response


@app.websocket("/ws")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    sid = str(uuid4())
    source = websocket.query_params.get("source", "auto")
    memory_key = None
    first_message = True
    try:
        while True:
            text = await websocket.receive_text()
            if first_message:
                first_message = False
                if len(text) <= 100 and text.lstrip().startswith("{"):
                    try:
                        message = json.loads(text)
                    except ValueError:
                        message = None
                    if isinstance(message, dict) and message.get("type") == "resume_chat":
                        chat_id = message.get("id")
                        if isinstance(chat_id, str) and re.fullmatch(r"[a-f0-9]{32}", chat_id):
                            memory_key = ("websocket", source, chat_id)
                        continue
            try:
                query = ChatQuery(text=text, session_id=sid, source=source)
                response = await answer_and_log(query, "websocket", memory_key=memory_key)
                await websocket.send_text(response["response"])
            except Exception:
                logger.exception("WebSocket question failed")
                await websocket.send_text("I could not process that question. Please shorten it or try again.")
            await websocket.send_text("[DONE]")
    except WebSocketDisconnect:
        sessions.pop(sid, None)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
