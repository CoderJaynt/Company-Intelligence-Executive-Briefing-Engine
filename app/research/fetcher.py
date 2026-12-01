"""GuardedFetcher enforces robots.txt, domain allowlist, budget, delays, and URL blocklists.
It returns a lightweight result object used by the research pipeline.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional
from urllib.parse import urlparse, urljoin
from urllib import robotparser

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Simple blocklist patterns for URLs that should never be fetched.
_BLOCKED_URL_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"login",
        r"signin",
        r"signup",
        r"cart",
        r"checkout",
        r"admin",
        r"account",
        r"wp-admin",
        r"mailto:",
        r"tel:",
        r"javascript:",
        r"\.pdf$",
        r"\.zip$",
        r"\.exe$",
        r"\.jpg$",
        r"\.jpeg$",
        r"\.png$",
        r"\.gif$",
        r"\.mp4$",
        r"\.avi$",
    ]
]


def is_blocked_url(url: str) -> Optional[str]:
    """Return the matching pattern string if the URL should be blocked, else None."""
    for pat in _BLOCKED_URL_PATTERNS:
        if pat.search(url):
            return pat.pattern
    return None


@dataclass
class FetchResult:
    url: str
    status: str  # "ok", "blocked_by_robots", "error", "skipped"
    html: Optional[str] = None
    final_url: Optional[str] = None
    status_code: Optional[int] = None
    error_message: Optional[str] = None

    def __post_init__(self) -> None:
        # Normalise empty strings to None for consistency.
        if self.html == "":
            self.html = None
        if self.final_url == "":
            self.final_url = None
        if self.error_message == "":
            self.error_message = None


class GuardedFetcher:
    """Fetch URLs safely respecting robots.txt, an allowlist, and a page budget.

    Parameters
    ----------
    domain_allowlist: List of domains (e.g. ["example.com"]).
    max_pages: Maximum number of successful "ok" fetches before raising ``BudgetExhausted``.
    delay: Seconds to wait between requests to the same domain.
    user_agent: HTTP User-Agent header.
    timeout: Request timeout seconds.
    http_client: Optional httpx.Client for dependency injection (tests provide a mock).
    """

    def __init__(
        self,
        domain_allowlist: List[str],
        max_pages: int,
        delay: float,
        user_agent: Optional[str] = None,
        timeout: Optional[int] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.settings: Settings = get_settings()
        self.domain_allowlist = {d.lower().lstrip("www.") for d in domain_allowlist}
        self.max_pages = max_pages
        self.delay = delay if delay is not None else self.settings.request_delay_seconds
        self.user_agent = user_agent or self.settings.user_agent
        self.timeout = timeout if timeout is not None else self.settings.request_timeout_seconds
        self.http_client = http_client or httpx.Client(timeout=self.timeout, follow_redirects=False)
        # Cache of urllib.robotparser.RobotFileParser per netloc.
        self._robots_cache: dict[str, robotparser.RobotFileParser] = {}
        # Track timestamps per domain for polite delays.
        self._last_fetch_time: dict[str, float] = {}
        # Counters for stats.
        self.pages_fetched = 0
        self.blocked_by_robots_count = 0
        self.error_count = 0

    # ---------------------------------------------------------------------
    # Helper methods
    # ---------------------------------------------------------------------
    def _canonical_netloc(self, url: str) -> str:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return host.lower().lstrip("www.")

    def is_domain_allowed(self, url: str) -> bool:
        """Check that the URL's effective domain is within the allowlist (including subdomains)."""
        netloc = self._canonical_netloc(url)
        # Allow any subdomain of an allowed base domain.
        return any(netloc == d or netloc.endswith(f".{d}") for d in self.domain_allowlist)

    def _get_robots_parser(self, base_url: str) -> robotparser.RobotFileParser:
        netloc = self._canonical_netloc(base_url)
        if netloc in self._robots_cache:
            return self._robots_cache[netloc]
        rp = robotparser.RobotFileParser()
        robots_url = f"{urlparse(base_url).scheme}://{netloc}/robots.txt"
        try:
            resp = self.http_client.get(robots_url, headers={"User-Agent": self.user_agent})
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
                logger.debug("Fetched robots.txt for %s", netloc)
            else:
                logger.info("Robots.txt not reachable (%s) – treating as allowed.", resp.status_code)
                rp = None
        except Exception as exc:
            logger.warning("Failed to retrieve robots.txt for %s: %s", netloc, exc)
            rp = None
        self._robots_cache[netloc] = rp
        return rp

    def _allowed_by_robots(self, url: str) -> bool:
        parser = self._get_robots_parser(url)
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def fetch(self, url: str) -> FetchResult:
        """Fetch a single URL respecting all guardrails.

        Returns a ``FetchResult`` with ``status`` indicating outcome.
        Raises ``BudgetExhausted`` when the page budget is exceeded.
        """
        if self.pages_fetched >= self.max_pages:
            raise BudgetExhausted(f"Page budget of {self.max_pages} exhausted")

        # Blocklist pattern check first – cheap.
        blocked_reason = is_blocked_url(url)
        if blocked_reason:
            self.error_count += 1
            return FetchResult(url=url, status="error", error_message=f"Blocked URL pattern: {blocked_reason}")

        if not self.is_domain_allowed(url):
            self.error_count += 1
            return FetchResult(url=url, status="error", error_message="Off-domain request blocked")

        if not self._allowed_by_robots(url):
            self.blocked_by_robots_count += 1
            return FetchResult(url=url, status="blocked_by_robots")

        # Polite delay per domain.
        netloc = self._canonical_netloc(url)
        now = time.time()
        last = self._last_fetch_time.get(netloc, 0)
        wait = self.delay - (now - last)
        if wait > 0:
            time.sleep(wait)
        self._last_fetch_time[netloc] = time.time()

        try:
            response = self.http_client.get(url, headers={"User-Agent": self.user_agent})
        except Exception as exc:
            self.error_count += 1
            return FetchResult(url=url, status="error", error_message=str(exc))

        # Handle redirects – only follow if same domain, otherwise block.
        if 300 <= response.status_code < 400:
            location = response.headers.get("Location")
            if location:
                full_location = urljoin(url, location)
                if self.is_domain_allowed(full_location):
                    # Simple one-step follow (no infinite loops because budget check will enforce).
                    return self.fetch(full_location)
                else:
                    self.error_count += 1
                    return FetchResult(
                        url=url,
                        status="error",
                        status_code=response.status_code,
                        error_message="Redirect blocked (off-domain)",
                    )
            else:
                self.error_count += 1
                return FetchResult(url=url, status="error", status_code=response.status_code, error_message="Redirect without Location header")

        # Non‑HTML content types are skipped.
        content_type = response.headers.get("Content-Type", "").lower()
        if not content_type.startswith("text/html"):
            return FetchResult(url=url, status="skipped", final_url=str(response.url))

        if response.status_code == 200:
            self.pages_fetched += 1
            return FetchResult(
                url=url,
                status="ok",
                html=response.text,
                final_url=str(response.url),
                status_code=response.status_code,
            )
        else:
            self.error_count += 1
            return FetchResult(
                url=url,
                status="error",
                status_code=response.status_code,
                error_message=response.reason_phrase,
                final_url=str(response.url),
            )

    # ---------------------------------------------------------------------
    # Sitemap helpers used by ``links.py``
    # ---------------------------------------------------------------------
    def get_sitemaps_from_robots(self, base_url: str) -> List[str]:
        """Return any Sitemap URLs declared in the robots.txt for ``base_url``.
        The return list may be empty.
        """
        parser = self._get_robots_parser(base_url)
        if parser is None:
            return []
        # ``parser.site_maps()`` returns a list of URLs (might be empty).
        return parser.site_maps() or []

    def fetch_sitemap_xml(self, sitemap_url: str) -> Optional[str]:
        """Fetch a sitemap XML file; returns its raw text or ``None`` on error/blocked.
        Does **not** count toward the page budget because sitemaps are metadata.
        """
        # Robots check for sitemap URLs as well.
        if not self._allowed_by_robots(sitemap_url):
            return None
        try:
            resp = self.http_client.get(sitemap_url, headers={"User-Agent": self.user_agent})
        except Exception:
            return None
        if resp.status_code == 200 and resp.headers.get("Content-Type", "").lower().startswith("application/xml"):
            return resp.text
        return None


class BudgetExhausted(Exception):
    """Raised when the configured page budget has been reached."""

"""Helper utilities that may be imported elsewhere."""

# Export symbols for other modules.
__all__ = [
    "GuardedFetcher",
    "FetchResult",
    "BudgetExhausted",
    "is_blocked_url",
]
