"""Bounded public-page ingestion. Never writes to digi.csv or follows authentication."""
import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
import httpx

BASE = "https://mybharat.gov.in/"
AGENT = "MyBharatQAIndexer/1.0"
ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"login|logout|sign.?in|register|password|otp|profile|dashboard|application|ticket|feedback|delete|submit|terms|policy", re.I)
logger = logging.getLogger(__name__)


def canonical(url):
    p = urlsplit(urljoin(BASE, url))
    if p.scheme != "https" or p.hostname != "mybharat.gov.in" or p.port not in (None, 443) or p.username or p.password:
        return None
    # Do not enumerate filter combinations, tracking URLs or form parameters.
    if p.query:
        return None
    path = p.path or "/"
    if BLOCK.search(path) or re.search(r"\.(pdf|jpg|png|gif|mp4|zip|svg|css|js)$", path, re.I):
        return None
    return urlunsplit(("https", "mybharat.gov.in", path, "", ""))


def flight_faqs(soup):
    """Read public Next.js hydration JSON, including length-prefixed text references.

    No JavaScript execution, hidden API calls or access-control bypass is involved.
    This handles the FAQ categories that are present in the response but not expanded.
    """
    pieces = []
    decoder = json.JSONDecoder()
    for script in soup.find_all("script"):
        text = script.string or script.get_text()
        marker = "self.__next_f.push("
        if marker in text:
            try:
                value, _ = decoder.raw_decode(text.split(marker, 1)[1])
                if value[0] == 1 and isinstance(value[1], str):
                    pieces.append(value[1])
            except (ValueError, IndexError, TypeError):
                continue
    blob, cursor, values = "".join(pieces).encode("utf-8"), 0, {}
    while cursor < len(blob):
        match = re.match(rb"([0-9a-f]+):", blob[cursor:])
        if not match:
            cursor += 1
            continue
        key = match[1].decode()
        start = cursor + match.end()
        text_header = re.match(rb"T([0-9a-f]+),", blob[start:])
        if text_header:
            offset = start + text_header.end()
            end = offset + int(text_header[1], 16)
            values[key] = blob[offset:end].decode("utf-8", errors="replace")
            cursor = end
        else:
            end = blob.find(b"\n", start)
            if end < 0:
                end = len(blob)
            try:
                values[key] = json.loads(blob[start:end])
            except ValueError:
                pass  # Module/import/hint records are not content JSON.
            cursor = end + 1
    found = []
    def walk(value):
        if isinstance(value, dict):
            question, answer = value.get("question"), value.get("answer")
            if isinstance(question, str) and isinstance(answer, str):
                if re.fullmatch(r"\$[0-9a-f]+", answer):
                    answer = values.get(answer[1:])
                if isinstance(answer, str) and answer and not answer.startswith("$"):
                    clean = BeautifulSoup(answer, "html.parser").get_text("\n", strip=True)
                    found.append({"prompt": re.sub(r"^Q\d+[.:]\s*", "", question),
                                  "completion": clean, "kind": "faq",
                                  "section": value.get("section", "FAQs")})
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    for value in values.values():
        walk(value)
    return found


def blocks_to_chunks(text, words=350, overlap=50):
    tokens = text.split()
    for start in range(0, len(tokens), words - overlap):
        part = tokens[start:start + words]
        if part:
            yield " ".join(part)
        if start + words >= len(tokens):
            break


def extract_records(markup, url):
    soup = BeautifulSoup(markup, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else "MY Bharat"
    records = flight_faqs(soup)
    links = [u for a in soup.find_all("a", href=True) if (u := canonical(urljoin(url, a["href"])))]
    for tag in soup.select("script, style, nav, header, footer, form, noscript, iframe, [role=navigation], [role=dialog], .modal, #loginModal"):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    # FAQ accordions often put the question in a button, not in a heading.
    question_tags = list(root.find_all(re.compile("^h[1-6]$")))
    question_tags += [b for b in root.find_all("button") if "?" in b.get_text(" ", strip=True)]
    consumed = set()
    for heading in question_tags:
        question = heading.get_text(" ", strip=True)
        if "?" not in question:
            continue
        container = heading.find_parent(class_=re.compile(r"accordion-item|faq-item|faq_item", re.I))
        if container:
            answer = container.get_text(" ", strip=True)
            if answer.startswith(question):
                answer = answer[len(question):].strip()
            consumed.add(id(container))
        else:
            paragraphs = []
            for item in heading.next_elements:
                if getattr(item, "name", None) and re.fullmatch(r"h[1-6]", item.name):
                    break
                if getattr(item, "name", None) in ("p", "li"):
                    paragraphs.append(item.get_text(" ", strip=True))
            answer = "\n".join(dict.fromkeys(paragraphs))
        if len(answer) >= 30:
            records.append({"prompt": question, "completion": answer, "kind": "faq"})
    # Remove FAQ containers from general text to avoid duplicate FAQ chunks.
    for container in list(root.find_all(class_=re.compile(r"accordion-item|faq-item|faq_item", re.I))):
        if id(container) in consumed:
            container.decompose()
    for tag in root.find_all("button"):
        tag.decompose()
    current_title, parts = title, []
    def flush():
        text = "\n".join(dict.fromkeys(parts))
        if len(text) >= 80:
            for chunk in blocks_to_chunks(text):
                records.append({"prompt": current_title, "completion": chunk, "kind": "section"})
    for node in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"]):
        if node.find_parent(["li", "table"]):
            continue
        text = node.get_text(" ", strip=True)
        if not text:
            continue
        if re.fullmatch(r"h[1-6]", node.name):
            flush()
            current_title, parts = text, []
        else:
            parts.append(text)
    flush()
    # Some sites have only div-based text. Keep that as extractive sections.
    if not records:
        for chunk in blocks_to_chunks(root.get_text(" ", strip=True)):
            if len(chunk) >= 80:
                records.append({"prompt": title, "completion": chunk, "kind": "section"})
    seen, cleaned = set(), []
    for row in records:
        key = hashlib.sha256((row["prompt"] + row["completion"]).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({**row, "id": "mybharat:" + key[:20], "source": "mybharat",
                        "title": title, "url": url})
    return cleaned, links


def write_snapshot(path, records, report):
    if not records:
        raise RuntimeError("No usable content extracted. Existing snapshot was preserved.")
    # Dedupe repeated page content; retain first source URL.
    seen, unique = set(), []
    for row in records:
        key = (row["prompt"], row["completion"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    payload = {"schema_version": 1, "fetched_at": datetime.now(timezone.utc).isoformat(),
               "records": unique, "crawl_report": report}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        tmp = stream.name
    os.replace(tmp, path)
    return len(unique)


def crawl(max_pages=50, max_depth=2, delay=3.0):
    records, report = [], {"fetched": [], "failed": [], "blocked": [], "pending": []}
    with httpx.Client(timeout=25, headers={"User-Agent": AGENT}, follow_redirects=False) as client:
        # Fail closed on network/permission errors; 404 means no robots file.
        robot_response = client.get(BASE + "robots.txt")
        robot = RobotFileParser()
        if robot_response.status_code == 404:
            robot.parse([])
        else:
            robot_response.raise_for_status()
            robot.parse(robot_response.text.splitlines())
        interval = max(delay, robot.crawl_delay(AGENT) or robot.crawl_delay("*") or 0)
        rate = robot.request_rate(AGENT) or robot.request_rate("*")
        if rate and rate.requests > 0:
            interval = max(interval, rate.seconds / rate.requests)
        queue = deque([(BASE, 0), (BASE + "faqs", 0), (BASE + "sitemap", 0)])
        visited = set()
        while queue and len(visited) < max_pages:
            url, depth = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            if not robot.can_fetch(AGENT, url):
                report["blocked"].append(url)
                continue
            time.sleep(interval)
            try:
                response = client.get(url)
                # Follow only allowed, same-host redirects; recheck robots at every hop.
                for _ in range(5):
                    if response.status_code not in (301, 302, 303, 307, 308):
                        break
                    target = canonical(urljoin(url, response.headers.get("location", "")))
                    if not target or not robot.can_fetch(AGENT, target):
                        raise ValueError("Redirect outside approved crawl scope")
                    time.sleep(interval)
                    url = target
                    response = client.get(url)
                if response.status_code == 429:
                    report["failed"].append({"url": url, "error": "Rate limited; crawl stopped"})
                    break
                response.raise_for_status()
                if "text/html" not in response.headers.get("content-type", ""):
                    continue
                if len(response.content) > 5_000_000:
                    raise ValueError("Page exceeds 5 MB")
                rows, links = extract_records(response.text, url)
                records.extend(rows)
                report["fetched"].append({"url": url, "records": len(rows)})
                if depth < max_depth:
                    queue.extend((link, depth + 1) for link in dict.fromkeys(links) if link not in visited)
            except (httpx.HTTPError, ValueError) as exc:
                report["failed"].append({"url": url, "error": str(exc)})
        report["pending"] = list(dict.fromkeys(url for url, _ in queue if url not in visited))
    return records, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-pages", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--delay", type=float, default=3)
    p.add_argument("--output", type=Path, default=ROOT / "data" / "mybharat.json")
    p.add_argument("--html-dir", type=Path, help="Import approved HTML files with manifest.json instead of network crawling")
    args = p.parse_args()
    if not 1 <= args.max_pages <= 500 or not 0 <= args.max_depth <= 5 or args.delay < 3:
        p.error("Use max-pages 1..500, max-depth 0..5, delay >= 3 seconds")
    if args.html_dir:
        manifest = json.loads((args.html_dir / "manifest.json").read_text(encoding="utf-8"))
        records, report = [], {"imported": [], "failed": []}
        for page in manifest:
            url = canonical(page["url"])
            if not url:
                raise ValueError("Manifest URL is outside the approved scope")
            path = (args.html_dir / page["file"]).resolve()
            if not path.is_relative_to(args.html_dir.resolve()):
                raise ValueError("Manifest file escapes import directory")
            rows, _ = extract_records(path.read_text(encoding="utf-8"), url)
            records.extend(rows)
            report["imported"].append({"url": url, "records": len(rows)})
    else:
        records, report = crawl(args.max_pages, args.max_depth, args.delay)
    count = write_snapshot(args.output, records, report)
    print(f"Saved {count} source sections/FAQs to {args.output}. Restart the app to reload RAM indexes.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
