"""Link normalization, homepage link extraction, and sitemap discovery."""

import logging
import xml.etree.ElementTree as ET
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

from app.research.fetcher import GuardedFetcher, is_blocked_url
from app.schemas import CandidateLink, FetchResult

logger = logging.getLogger(__name__)

TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "_hsenc",
        "_hsmi",
        "igshid",
        "ref",
    }
)


def normalize_url(url: str, base_url: Optional[str] = None) -> Optional[str]:
    """Normalize a URL by resolving relative paths, stripping fragments/tracking params/trailing slashes."""
    if url is None:
        return None
    raw = str(url).strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered.startswith(("mailto:", "tel:", "javascript:", "data:")):
        return None

    base_str = str(base_url) if base_url else None
    resolved = urljoin(base_str, raw) if base_str else raw
    parsed = urlparse(resolved)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        return None

    host = parsed.hostname.lower() if parsed.hostname else ""
    if not host:
        return None
    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443) or port is None:
        netloc = host
    else:
        netloc = f"{host}:{port}"

    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query = urlencode(filtered_params, doseq=True)

    return urlunparse((scheme, netloc, path, "", query, ""))


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """Parse sitemap XML into (page_urls, child_sitemap_urls)."""
    page_urls: list[str] = []
    child_sitemaps: list[str] = []
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        logger.debug("Failed to parse sitemap XML: %s", exc)
        return page_urls, child_sitemaps

    root_tag = root.tag.lower().split("}")[-1]
    if root_tag == "sitemapindex":
        for elem in root:
            if elem.tag.lower().split("}")[-1] == "sitemap":
                for child in elem:
                    if child.tag.lower().split("}")[-1] == "loc" and child.text:
                        child_sitemaps.append(child.text.strip())
    elif root_tag == "urlset":
        for elem in root:
            if elem.tag.lower().split("}")[-1] == "url":
                for child in elem:
                    if child.tag.lower().split("}")[-1] == "loc" and child.text:
                        page_urls.append(child.text.strip())
    return page_urls, child_sitemaps


def extract_homepage_links(
    html: str,
    base_url: str,
    fetcher: GuardedFetcher,
) -> list[CandidateLink]:
    """Extract normalized internal links and anchor text from HTML."""
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    candidates: list[CandidateLink] = []

    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href")
        if not isinstance(href, str):
            continue
        norm = normalize_url(href, base_url=base_url)
        if not norm or norm in seen:
            continue
        if is_blocked_url(norm) is not None or not fetcher.is_domain_allowed(norm):
            continue

        text = " ".join(anchor.get_text(" ", strip=True).split())[:200]
        seen.add(norm)
        candidates.append(CandidateLink(url=norm, anchor_text=text, source="homepage"))

    return candidates


def collect_links(
    homepage_url: str,
    fetcher: GuardedFetcher,
    max_sitemap_urls: int = 300,
    max_sitemap_fetches: int = 5,
) -> tuple[FetchResult, list[CandidateLink]]:
    """Fetch homepage and sitemaps via GuardedFetcher, returning homepage FetchResult and deduplicated CandidateLinks."""
    homepage_result = fetcher.fetch(homepage_url)
    effective_home_url = homepage_result.final_url or homepage_url
    norm_home = normalize_url(effective_home_url) or normalize_url(homepage_url) or homepage_url

    candidates_by_url: dict[str, CandidateLink] = {}

    if homepage_result.status == "ok" and homepage_result.html:
        for link in extract_homepage_links(homepage_result.html, effective_home_url, fetcher):
            if link.url != norm_home and link.url not in candidates_by_url:
                candidates_by_url[link.url] = link

    parsed_home = urlparse(norm_home)
    origin = f"{parsed_home.scheme}://{parsed_home.netloc}"

    sitemap_queue: list[str] = []
    for sm_url in fetcher.get_sitemaps_from_robots(norm_home):
        if sm_url not in sitemap_queue:
            sitemap_queue.append(sm_url)
    default_sitemap = f"{origin}/sitemap.xml"
    if default_sitemap not in sitemap_queue:
        sitemap_queue.append(default_sitemap)

    visited_sitemaps: set[str] = set()
    sitemap_urls_collected = 0
    sitemap_fetches = 0

    while sitemap_queue and sitemap_fetches < max_sitemap_fetches and sitemap_urls_collected < max_sitemap_urls:
        sm_url = sitemap_queue.pop(0)
        if sm_url in visited_sitemaps:
            continue
        visited_sitemaps.add(sm_url)
        sitemap_fetches += 1

        xml_text = fetcher.fetch_sitemap_xml(sm_url)
        if not xml_text:
            continue

        page_urls, child_sitemaps = parse_sitemap_xml(xml_text)
        for child_sm in child_sitemaps:
            if child_sm not in visited_sitemaps and child_sm not in sitemap_queue:
                sitemap_queue.append(child_sm)

        for raw_url in page_urls:
            if sitemap_urls_collected >= max_sitemap_urls:
                break
            norm = normalize_url(raw_url, base_url=origin)
            if not norm or norm == norm_home:
                continue
            if is_blocked_url(norm) is not None or not fetcher.is_domain_allowed(norm):
                continue
            sitemap_urls_collected += 1
            if norm not in candidates_by_url:
                candidates_by_url[norm] = CandidateLink(url=norm, anchor_text="", source="sitemap")

    return homepage_result, list(candidates_by_url.values())
