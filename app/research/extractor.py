"""Clean text and title extraction using trafilatura with BeautifulSoup fallback."""

import hashlib
import logging
import re
import datetime as _dt
import trafilatura
from bs4 import BeautifulSoup

from app.schemas import ExtractedDocument

logger = logging.getLogger(__name__)


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def _extract_title_bs4(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return " ".join(soup.title.string.split())[:500]
    h1 = soup.find("h1")
    if h1:
        return " ".join(h1.get_text(" ", strip=True).split())[:500]
    return ""


def extract_document(
    html: str,
    url: str,
    max_chars: int = 6000,
) -> ExtractedDocument:
    """Extract main readable text and title from HTML, truncate, and compute SHA-256 hash."""
    title = ""
    text = ""

    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        if meta and meta.title:
            title = " ".join(meta.title.split())[:500]
    except Exception as exc:
        logger.debug("trafilatura metadata extraction error for %s: %s", url, exc)

    try:
        extracted = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_precision=False,
        )
        if extracted:
            text = _clean_whitespace(extracted)
    except Exception as exc:
        logger.debug("trafilatura text extraction error for %s: %s", url, exc)

    if not text or not title:
        soup = BeautifulSoup(html, "lxml")
        if not title:
            title = _extract_title_bs4(soup)
        if not text:
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()
            text = _clean_whitespace(soup.get_text("\n", strip=True))

    if len(text) > max_chars:
        text = text[:max_chars].rstrip()

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return ExtractedDocument(
        company_id=0,  # will be replaced by pipeline with real company ID
        url=url,
        title=title,
        text=text,
        content_hash=content_hash,
        fetched_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        status="ok",
        source_type="company_site",
    )
