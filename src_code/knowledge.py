"""Independent in-memory knowledge stores; the CSV is never modified."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MYBHARAT_HOSTS = {"mybharat.gov.in"}
MYBHARAT_REFERENCE_HOSTS = MYBHARAT_HOSTS | {
    "support.mybharat.gov.in", "www.pib.gov.in", "sports.andamannicobar.gov.in",
}
GENERIC_QUERY_WORDS = ENGLISH_STOP_WORDS | {
    "apply", "bharat", "digilocker", "document", "file", "find", "hello", "help",
    "mera", "new", "number", "open", "portal", "recent", "start", "steps", "using", "yuva",
    "change", "edit", "modify", "correct", "update", "updated", "updating",
    "explain", "tell", "continue", "details", "detail", "related",
}
SCOPE_WORDS = {"account", "app", "application", "participant", "platform", "user", "website", "youth"}
SPELLING_TERMS = (
    "Aadhaar", "Bharat", "DigiLocker", "experiential", "learning", "register", "registration",
    "receive", "download", "certificate", "password", "volunteer", "volunteering", "retrieve",
    "licence", "license", "referral", "eligibility", "programme", "application", "documents", "support",
    "account", "answer", "answers", "helpdesk", "helpline", "ticket", "process",
)
CANONICAL_SPELLINGS = {term.casefold(): term for term in SPELLING_TERMS}
KNOWN_TYPOS = {
    "vbydl": "VBYLD", "didnt": "did not", "quzi": "quiz", "qiuz": "quiz",
    "refferal": "referral", "mybahrat": "MY Bharat", "cant": "can't",
}
SPELLING_TOKENS = re.compile(r"https?://\S+|\w+(?:[./@-]\w+)*", re.I)
PROTECTED_DOMAINS = {"digilocker", "mybharat", "pan", "aadhaar", "uan", "vbyld"}
PROTECTED_QUERY_SPANS = re.compile(
    r"""((?:\bhttps?://|\bwww\.)[^\s<>"']+|[\w.!#$%&'*+/=?^`{|}~-]+@[\w.-]+\.[a-z]{2,}"""
    r"""|(?<!\w)(?:"[^"\n]+"|'[^'\n]+')(?!\w)"""
    r"""|\b(?:(?:my bharat |profile |user )?id|username|(?:pan|uan|aadhaar|document|reference|ticket)(?:\s+(?:number|id|code))?)\s*[:=]\s*\S+"""
    r"""|\b(?:my name is\s+|(?:full\s+)?name\s*[:=]\s*|(?:mr|mrs|ms|dr|shri|smt)\.\s+)"""
    r"""[\w'’-]+(?:[ \t]+[\w'’-]+){0,3})""",
    re.I,
)
JOINED_REGISTRATION = re.compile(r"\bregisterin(?=\s+my\s*bhar(?:a)?t\b)", re.I)


def normalize_query_text(text):
    return "".join(
        part if index % 2 else re.sub(r"\s+", " ", part)
        for index, part in enumerate(PROTECTED_QUERY_SPANS.split(text))
    ).strip()


DIGILOCKER_FAQ_ALIASES = {
    "1": ["What is DigiLocker?"],
    "9": ["How do I reset my password?", "How do I reset my DigiLocker password?", "How do I reset my Security PIN?"],
    "44": ["How do I retrieve my driving licence?", "How do I retrieve my driving license?"],
}
FAQ_PARAPHRASES = tuple((re.compile(pattern), replacement) for pattern, replacement in (
    (r"^(?:please|kindly)\b[, ]*", ""),
    (r"(?:[, ]+)(?:please|kindly)$", ""),
    (r"\bwe\b", "i"),
    (r"\bour\b", "my"),
    (r"^(?:(?:can|could) you )?(?:please )?(?:tell me|explain) (?=how|what|where|when|who|why)", ""),
    (r"^(how|where) i (can|could|do)\b", r"\1 \2 i"),
    (r"^(?:am|are) i allowed to\b", "can i"),
    (r"^could i\b", "can i"),
    (r"^(how|where) (?:can|could|do) i\b", r"\1 do i"),
    (r"^do i (?:need|have) to\b", "is it required to"),
    (r"^what is meant by\b", "what is"),
    (r"^what does ([\w '’-]+) mean$", r"what is \1"),
    (r"\b(?:log|sign)[ -]in\b|\blogin\b", "sign in"),
    (r"\b(?:log|sign)[ -]into\b", "sign in to"),
    (r"\b(?:sign[ -]up|register)\b", "register"),
    (r"\b(?:signing[ -]up|registering)\b", "registering"),
    (r"\be-mail\b", "email"),
    (r"\bmybharat(?:\.gov\.in)?\b", "my bharat"),
    (r"^my bharat registration (?:process|steps)$", "how do i register on my bharat"),
    (r"\bnational service scheme\b", "nss"),
    (r"\btake part in\b", "participate in"),
    (r"\bphotos?\b", lambda match: "images" if match[0].endswith("s") else "image"),
    (r"\bmobile application\b", "mobile app"),
    (r"\b(?:mandatory|compulsory)\b", "required"),
    (r"\bprograms?\b", lambda match: "programmes" if match[0].endswith("s") else "programme"),
    (r"\borganizations?\b", lambda match: match[0].replace("z", "s")),
    (r"\bmy bharat (?:site|website)\b", "my bharat portal"),
    (r"\bregister(?= (?:an?|the|my) organisation\b)", "create"),
    (r"\bmore than one referral codes?\b", "multiple referral codes"),
    (r"\b(?:create|make|generate)(?= (?:a |an |the |my |multiple )?referral codes?\b)", "generate"),
))
FAQ_PUNCTUATION = str.maketrans("’‘“”", "''\"\"")
FAQ_EQUIVALENCE_MODEL = "cross-encoder/quora-distilroberta-base"
FAQ_EVIDENCE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
FAQ_CANDIDATE_FLOOR = 0.55
FAQ_EQUIVALENCE_FLOOR = 0.93
FAQ_EQUIVALENCE_MARGIN = 0.06
FAQ_EVIDENCE_SIMILARITY_FLOOR = 0.65
FAQ_EVIDENCE_EQUIVALENCE_FLOOR = 0.75
FAQ_ANSWER_EVIDENCE_FLOOR = 2.5
FAQ_SCOPE_TERMS = {
    "registration": r"register(?:ed|ing)?|registration",
    "volunteering": r"volunteer(?:s|ing)?",
    "international": r"international|overseas|foreign|abroad|outside india",
    "indian": r"indian|in india",
    "organisation": r"organisations?",
    "school": r"schools?",
    "college": r"colleges?",
    "mbo": r"mbos?",
    "child": r"child(?:ren)?|minor|underage",
    "otp": r"otps?|one.time passwords?",
    "password": r"passwords?",
    "helpdesk": r"help[ -]?(?:desk|line)|customer (?:care|support)|technical support|my bharat support|support (?:number|hours|email)",
    "ticket": r"tickets?",
    "certificate": r"certificates?",
    "referral": r"referrals?|invit(?:e|ation) codes?",
    "quiz": r"quizzes|quiz",
    "essay": r"essays?",
    "result": r"results?|shortlists?",
    "vbyld": r"vbyld|viksit bharat young leaders dialogue",
    "elp": r"elps?|experiential learning",
    "job": r"jobs?|employment|placements?",
    "loan": r"loans?",
    "video": r"videos?",
}
FAQ_SCOPE_PATTERNS = tuple(
    (name, re.compile(rf"\b(?:{terms})\b")) for name, terms in FAQ_SCOPE_TERMS.items()
)
FAQ_NEGATION = re.compile(r"\b(?:not|never|no|cannot|without)\b|n't\b")
FAQ_CONSTRAINT = re.compile(r"\b(without|before|after|instead of|unless|except|only if|even if|for each)\b")
FAQ_NUMBERS = re.compile(r"\b(?:\d+(?:[.,]\d+)*|zero|one|two|three|four|five|six|seven|eight|nine|ten|once|twice|multiple)\b")
FAQ_COMPOUND = re.compile(r"\b(?:or|and)\b")
FAQ_META_INSTRUCTION = re.compile(r"\bignore (?:all |the )?(?:previous|prior|above) instructions\b")
FAQ_INTERROGATIVE = re.compile(r"^(where|when|who|why|how many|how much|how often)\b")
EXACT_DETAILS = (
    re.compile(r"\brenew(?:al|als|ed|ing)?\b", re.I),
    re.compile(r"\b(?:fees?|costs?|charg(?:e|es|ed)|pric(?:e|es)|free)\b", re.I),
)
EDIT_REQUEST = re.compile(r"\b(?:update|change|correct|edit|modify)\b", re.I)
PROFILE_FIELDS = tuple(
    re.compile(rf"\b(?:{field})\b", re.I)
    for field in (r"(?<!email )(?<!e-mail )address", "e-?mail(?: address)?", "(?:mobile|phone) number",
                  "date of birth|dob", "password", "name", "pin")
)


def one_edit_apart(word, target):
    if len(word) == len(target):
        changes = [i for i, (left, right) in enumerate(zip(word, target)) if left != right]
        if len(changes) == 1:
            return True
        return (len(changes) == 2 and changes[1] == changes[0] + 1
                and word[changes[0]:changes[1] + 1] == target[changes[0]:changes[1] + 1][::-1])
    if abs(len(word) - len(target)) != 1:
        return False
    longer, shorter = (word, target) if len(word) > len(target) else (target, word)
    return any(longer[:i] + longer[i + 1:] == shorter for i in range(len(longer)))


def correct_question_spelling(text, vocabularies=()):
    def replace(match):
        original = match[0]
        word = original.casefold()
        if word in PROTECTED_DOMAINS:
            return original
        if word in KNOWN_TYPOS and (original.islower() or word in {"vbydl", "mybahrat"}):
            return KNOWN_TYPOS[word]
        if len(word) < 5 or not original.isalpha() or original.isupper():
            return original
        if word in CANONICAL_SPELLINGS or any(word in vocabulary for vocabulary in vocabularies):
            return original
        candidates = [term for spelling, term in CANONICAL_SPELLINGS.items() if one_edit_apart(word, spelling)]
        if len(candidates) != 1:
            return original
        candidate = candidates[0]
        if candidate == "Bharat" and not re.search(r"\bmy\s+$", match.string[:match.start()], re.I):
            return original
        if original[0].isupper() and candidate not in {"DigiLocker", "Aadhaar", "Bharat"}:
            return original
        return candidate

    return "".join(
        part if index % 2 else SPELLING_TOKENS.sub(replace, JOINED_REGISTRATION.sub("register in", part))
        for index, part in enumerate(PROTECTED_QUERY_SPANS.split(text))
    )


def normalize_question(text):
    return " ".join(text.casefold().split()).strip(" ?.!")


def normalize_mybharat_question(text):
    return normalize_question(text).translate(FAQ_PUNCTUATION)


def normalize_faq_paraphrase(text):
    # Keep sentence order and all other words, including qualifiers and negatives.
    text = normalize_mybharat_question(text)
    for pattern, replacement in FAQ_PARAPHRASES:
        text = pattern.sub(replacement, text)
    return text.strip(" ?.!")


def faq_scope(text):
    text = normalize_faq_paraphrase(text)
    # A fuzzy match must not answer a fragment of a multi-question request.
    if not text or "?" in text or len(text) > 500 or FAQ_META_INSTRUCTION.search(text):
        return None
    return (
        frozenset(name for name, pattern in FAQ_SCOPE_PATTERNS if pattern.search(text)),
        bool(FAQ_NEGATION.search(text)),
        tuple(sorted(FAQ_NUMBERS.findall(text))),
        tuple(FAQ_COMPOUND.findall(text)),
        tuple(FAQ_CONSTRAINT.split(text)[1:]),
    )


def compatible_question_intent(question, prompt):
    requested = FAQ_INTERROGATIVE.match(normalize_faq_paraphrase(question))
    candidate = FAQ_INTERROGATIVE.match(normalize_faq_paraphrase(prompt))
    return not requested or not candidate or requested[1] == candidate[1]


def topic_terms(text):
    text = re.sub(r"https?://\S+|\bdigi[\s-]+locker\b", " ", text.casefold())
    text = re.sub(r"\b(?:sign(?:ing)?[\s-]+up|registration|registering|registered)\b", "register", text)
    text = re.sub(r"\bvolunteering\b", "volunteer", text)
    text = re.sub(r"\b(?:deactivate|deactivating|deactivation|close|closing|deleting)\b", "delete", text)
    words = re.findall(r"[^\W_]+", text)
    normalized = {
        word[:-3] + "y" if len(word) > 5 and word.endswith("ies")
        else word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss")
        else word
        for word in words if len(word) > 1 and word not in GENERIC_QUERY_WORDS
    }
    return normalized - GENERIC_QUERY_WORDS


def supports_request(question, record):
    evidence = f'{record["prompt"]}\n{record["completion"]}'
    details = (*EXACT_DETAILS, *PROFILE_FIELDS) if EDIT_REQUEST.search(question) else EXACT_DETAILS
    if any(pattern.search(question) and not pattern.search(evidence) for pattern in details):
        return False
    requested = topic_terms(question)
    requested = requested - SCOPE_WORDS or requested
    return not requested or bool(requested & topic_terms(evidence))


def validate_source_url(url, allowed_hosts):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in allowed_hosts
            or parsed.username is not None or parsed.password is not None):
        raise ValueError("Snapshot contains an unapproved source URL")


def load_digilocker(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "prompt", "completion"}.issubset(reader.fieldnames or []):
            raise ValueError("digi.csv must contain id, prompt, completion")
        rows = []
        for row in reader:
            if row["prompt"].strip() and row["completion"].strip():
                entry = {**row, "source": "digilocker", "url": "", "title": "DigiLocker FAQ", "kind": "faq"}
                if row["id"] in DIGILOCKER_FAQ_ALIASES:
                    entry["aliases"] = DIGILOCKER_FAQ_ALIASES[row["id"]]
                rows.append(entry)
    if not rows:
        raise ValueError("DigiLocker CSV is empty")
    return rows


def load_website(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported website snapshot schema")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("MY Bharat records must be an array")
    for row in records:
        if (not isinstance(row, dict) or row.get("source") != "mybharat"
                or not isinstance(row.get("id", ""), str)
                or any(not isinstance(row.get(field), str) or not row[field].strip()
                       for field in ("title", "prompt", "completion", "url"))):
            raise ValueError("Invalid MY Bharat record")
        aliases = row.get("aliases", [])
        if "answer_outcome" in row and row["answer_outcome"] not in ("clarification", "unverified"):
            raise ValueError("Invalid MY Bharat answer outcome")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise ValueError("Invalid MY Bharat question aliases")
        followups = row.get("followups", {})
        if not isinstance(followups, dict) or any(not isinstance(target, str) for target in followups.values()):
            raise ValueError("Invalid MY Bharat follow-ups")
        validate_source_url(row["url"], MYBHARAT_HOSTS)
        citations = row.get("related_sources", [])
        if not isinstance(citations, list):
            raise ValueError("Invalid MY Bharat citations")
        for citation in citations:
            if (not isinstance(citation, dict) or not isinstance(citation.get("title"), str)
                    or not isinstance(citation.get("url"), str)):
                raise ValueError("Invalid MY Bharat citation")
            validate_source_url(citation["url"], MYBHARAT_REFERENCE_HOSTS)
    return records, payload.get("fetched_at")


class Encoder:
    def __init__(self, backend, model_path, all_texts):
        self.backend = backend
        if backend == "semantic":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_path)
            self.name = model_path
        elif backend == "tfidf-preview":
            from sklearn.feature_extraction.text import TfidfVectorizer
            # Explicit preview only: never silently substitute for MiniLM.
            self.model = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self.model.fit(all_texts)
            self.name = "TF-IDF preview (not semantic embeddings)"
        else:
            raise ValueError("EMBEDDING_BACKEND must be semantic or tfidf-preview")

    def encode(self, texts):
        if self.backend == "semantic":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")
        return self.model.transform(texts)


class Reranker:
    def __init__(self, model_path):
        from sentence_transformers import CrossEncoder

        self.name = model_path
        self.model = CrossEncoder(model_path, max_length=512, trust_remote_code=False)

    def scores(self, question, passages):
        # https://sbert.net/docs/package_reference/cross_encoder/model.html
        scores = self.model.predict([(question, passage) for passage in passages], show_progress_bar=False)
        if np.shape(scores) != (len(passages),) or not np.isfinite(scores).all():
            raise ValueError("Reranker did not return one finite relevance score per candidate")
        return scores

    def rank(self, question, records):
        scores = self.scores(question, [KnowledgeStore.search_text(row) for row in records])
        ranked = sorted(zip(scores, records), key=lambda item: item[0], reverse=True)
        return [{**row, "rerank_score": float(score)} for score, row in ranked]


class FAQEquivalence:
    def __init__(self, model_path):
        from sentence_transformers import CrossEncoder

        self.name = model_path
        self.model = CrossEncoder(model_path, max_length=512, trust_remote_code=False)

    def scores(self, question, prompts):
        pairs = [(left, right) for prompt in prompts for left, right in ((question, prompt), (prompt, question))]
        scores = np.asarray(self.model.predict(pairs, show_progress_bar=False))
        if scores.size != len(pairs) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("FAQ equivalence model did not return probabilities for all question pairs")
        # Require the model to agree regardless of the order of the two questions.
        return scores.reshape(-1, 2).min(axis=1)


class KnowledgeStore:
    def __init__(self, records, encoder, faq_equivalence=None, faq_evidence=None):
        self.records, self.encoder, self.faq_equivalence = records, encoder, faq_equivalence
        self.faq_evidence = faq_evidence
        self.question_words = {
            word for row in records for prompt in (row["prompt"], *row.get("aliases", []))
            for word in re.findall(r"\b[^\W_]+\b", prompt.casefold())
        }
        self.faq_by_question = defaultdict(list)
        self.faq_by_paraphrase = defaultdict(list)
        for row in records:
            if row["source"] == "mybharat" and row.get("kind") == "faq":
                for question in (row["prompt"], *row.get("aliases", [])):
                    self.faq_by_question[normalize_mybharat_question(question)].append(row)
        for question, matches in self.faq_by_question.items():
            # Resolve canonical duplicates before comparing different wordings.
            guided = [row for row in matches if row.get("id", "").startswith("mybharat:guided:")]
            answers = guided or matches
            self.faq_by_question[question] = answers
            self.faq_by_paraphrase[normalize_faq_paraphrase(question)].extend(answers)
        self.faq_candidates = []
        self.faq_vectors = None
        if faq_equivalence is not None:
            for prompt, matches in self.faq_by_question.items():
                scope = faq_scope(prompt)
                if scope is not None and len({row["completion"] for row in matches}) == 1:
                    self.faq_candidates.append((prompt, scope, matches[0]))
            if self.faq_candidates:
                self.faq_vectors = encoder.encode([prompt for prompt, _, _ in self.faq_candidates])
        self.index = self.vectors = None
        if records:
            self.vectors = encoder.encode([self.search_text(r) for r in records])
            if encoder.backend == "semantic":
                import faiss
                self.index = faiss.IndexFlatIP(self.vectors.shape[1])
                self.index.add(self.vectors)

    @staticmethod
    def search_text(row):
        # Preserve original DigiLocker prompt-only embedding behavior.
        if row["source"] == "digilocker":
            return row["prompt"]
        return f'{row["title"]}. {row["prompt"]}. {row["completion"]}'

    @staticmethod
    def matches_question(row, question, *, allow_paraphrase=False):
        normalize = normalize_faq_paraphrase if allow_paraphrase else normalize_question
        query = normalize(question)
        return any(normalize(prompt) == query for prompt in [row["prompt"], *row.get("aliases", [])])

    def match_faq(self, *questions, contextual_query=None, allow_semantic=True, report_ambiguity=False):
        ambiguous = {"match_type": "ambiguous"} if report_ambiguity else None
        indexes = ((self.faq_by_question, normalize_mybharat_question, True),
                   (self.faq_by_paraphrase, normalize_faq_paraphrase, False))
        for forms in (questions, (contextual_query,)):
            for question in filter(None, forms):
                for index, normalize, exact in indexes:
                    matches = index.get(normalize(question), [])
                    if not matches:
                        continue
                    # Distinct answers for the same wording require clarification.
                    if len({row["completion"] for row in matches}) == 1:
                        return {**matches[0], "score": 1.0, "exact_match": exact}
                    return ambiguous
        if not allow_semantic or not questions:
            return None
        candidates = {}
        for question in dict.fromkeys(filter(None, questions)):
            matches = self._spelling_candidates(question, indexes)
            for row in matches:
                candidates.setdefault(row["completion"], row)
        if len(candidates) == 1:
            return {**next(iter(candidates.values())), "score": 1.0, "exact_match": False, "match_type": "spelling"}
        if candidates:
            return ambiguous
        if self.faq_vectors is None:
            return None
        match = self.match_semantic_faq(*questions)
        # Only a rewritten question can be compared by meaning. Appended chat context
        # would allow the earlier answer to dominate the user's latest request.
        if match is None and contextual_query and "\nContext:" not in contextual_query:
            match = self.match_semantic_faq(contextual_query)
            if match:
                match["contextual_match"] = True
        return ambiguous if match and match.get("match_type") == "ambiguous" else match

    def _spelling_candidates(self, question, indexes):
        if faq_scope(question) is None:
            return []
        best_count = 3
        matched_answers = {}
        protected = {
            word for span in PROTECTED_QUERY_SPANS.finditer(question)
            for word in re.findall(r"\w+", span[0].casefold())
        }
        for index, normalize, _ in indexes:
            words = normalize(question).split()
            # Keep recognized words, numeric limits, punctuation, and identifiers intact.
            editable = {
                word for word in words
                if len(word) >= 4 and word.isascii() and word.isalpha()
                and word not in self.question_words and word not in ENGLISH_STOP_WORDS
                and word not in protected and word not in PROTECTED_DOMAINS
            }
            if len(words) < 3 or not editable:
                continue
            for wording, records in index.items():
                candidate = wording.split()
                if len(candidate) != len(words):
                    continue
                differences = [(word, expected) for word, expected in zip(words, candidate) if word != expected]
                count = len(differences)
                if not 0 < count <= best_count or not all(
                    word in editable and expected.isalpha() and one_edit_apart(word, expected)
                    for word, expected in differences
                ):
                    continue
                if count < best_count:
                    best_count = count
                    matched_answers.clear()
                for record in records:
                    matched_answers.setdefault(record["completion"], record)
        return list(matched_answers.values())

    def match_semantic_faq(self, *questions):
        queries = [query for query in dict.fromkeys(normalize_mybharat_question(q) for q in questions if q)
                   if faq_scope(query) is not None]
        if not queries:
            return None
        vectors = self.encoder.encode(queries)
        by_answer = {}
        for query, vector in zip(queries, vectors):
            ranked, match_type = self._rank_faq(query, self.faq_vectors @ vector)
            for score, (_, row, _) in ranked:
                answer = row["completion"]
                if answer not in by_answer or score > by_answer[answer]["score"]:
                    by_answer[answer] = {**row, "score": float(score), "exact_match": False, "match_type": match_type}
        ranked = sorted(by_answer.values(), key=lambda row: row["score"], reverse=True)
        if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < FAQ_EQUIVALENCE_MARGIN:
            return {"match_type": "ambiguous"}
        return ranked[0] if ranked else None

    def _rank_faq(self, query, similarity):
        scope = faq_scope(query)
        shortlisted = []
        for i in np.argsort(-similarity):
            if similarity[i] < FAQ_CANDIDATE_FLOOR or len(shortlisted) == 12:
                break
            prompt, candidate_scope, record = self.faq_candidates[i]
            if candidate_scope == scope and compatible_question_intent(query, prompt):
                shortlisted.append((prompt, record, float(similarity[i])))
        if not shortlisted:
            return [], None
        scores = self.faq_equivalence.scores(query, [prompt for prompt, _, _ in shortlisted])
        ranked = sorted(zip(scores, shortlisted), key=lambda hit: hit[0], reverse=True)
        match_type = "semantic"
        if ranked[0][0] < FAQ_EQUIVALENCE_FLOOR:
            ranked = self.answer_supported_faqs(query, ranked)
            match_type = "answer_supported"
        return ranked, match_type

    def answer_supported_faqs(self, question, ranked):
        if self.faq_evidence is None:
            return []
        plausible = [
            hit for hit in ranked
            if hit[0] >= FAQ_EVIDENCE_EQUIVALENCE_FLOOR - FAQ_EQUIVALENCE_MARGIN
            and hit[1][2] >= FAQ_EVIDENCE_SIMILARITY_FLOOR
            and supports_request(question, hit[1][1])
        ]
        if not plausible or plausible[0][0] < FAQ_EVIDENCE_EQUIVALENCE_FLOOR:
            return []
        answers = list(dict.fromkeys(hit[1][1]["completion"] for hit in plausible))
        scores = self.faq_evidence.scores(question, answers)
        supported = {answer for answer, score in zip(answers, scores) if score >= FAQ_ANSWER_EVIDENCE_FLOOR}
        matches = [hit for hit in plausible if hit[1][1]["completion"] in supported]
        return matches if matches and matches[0][0] >= FAQ_EVIDENCE_EQUIVALENCE_FLOOR else []

    def search(self, question, k=4, *, contextual_query=None):
        if not self.records:
            return []
        for query in (question, contextual_query):
            if query:
                for row in self.records:
                    if self.matches_question(row, query):
                        return [{**row, "score": 1.0, "exact_match": True}]
        retrieval_text = contextual_query or question
        vector = self.encoder.encode([retrieval_text])
        k = min(k, len(self.records))
        if self.index is not None:
            scores, ids = self.index.search(vector, k)
            return [{**self.records[int(i)], "score": float(s)}
                    for s, i in zip(scores[0], ids[0]) if i >= 0]
        scores = (self.vectors @ vector.T).toarray().ravel()
        ids = np.argsort(-scores)[:k]
        return [{**self.records[int(i)], "score": float(scores[i])} for i in ids]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
