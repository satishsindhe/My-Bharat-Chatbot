"""Write one structured record per chat turn for knowledge-base review."""

import json
import logging
import os
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import uuid4


logger = logging.getLogger(__name__)
write_lock = Lock()
EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
PHONE_OR_ID = re.compile(r"(?<!\w)\+?(?:\d[ .()\t-]?){9,}\d(?!\w)")
VERIFICATION_CODE = re.compile(r"\b((?:otp|pin|verification code)\s*(?:[:=]\s*|is\s+)?)(?:\d[ -]?){3,7}\d\b", re.I)
SECRET = re.compile(
    r"""\b((?:password|passcode|(?:access |reset )?token|api[ _-]?key|my bharat(?: profile)? id|aadhaar)"""
    r"""\s*(?:[:=]\s*|is\s+))(?!(?:not|incorrect|wrong|invalid|expired|missing|required)\b)"""
    r"""(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;]+)""",
    re.I,
)


def redact_question(question):
    text = question.strip()
    text = EMAIL.sub("[redacted]", text)
    text = PHONE_OR_ID.sub("[redacted]", text)
    text = VERIFICATION_CODE.sub(r"\1[redacted]", text)
    text = SECRET.sub(r"\1[redacted]", text)
    return "[redacted]" if re.fullmatch(r"(?:\d[ -]?){3,7}\d", text) else text


def write_log(path, line=b""):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with write_lock, os.fdopen(os.open(path, flags, 0o600), "ab") as log_file:
            log_file.write(line)
    except OSError:
        logger.warning("Could not write the chatbot question log at %s", path)


def record_question(path, question, session_id, entry_point, portal, outcome):
    if not question.strip():
        return
    group = sha256(f"{entry_point}:{session_id}".encode("utf-8", errors="replace")).hexdigest()[:32]
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": uuid4().hex,
        "session_id": group,
        "entry_point": entry_point,
        "portal": portal,
        "question": redact_question(question),
        "answered": "yes" if outcome in ("answered", "external_answer") else "no",
        "outcome": outcome,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    write_log(path, line.encode("utf-8", errors="backslashreplace"))
