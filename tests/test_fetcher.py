"""Unit tests for GuardedFetcher."""

import httpx
import pytest

from app.research.fetcher import BudgetExhausted, GuardedFetcher


def _build_mock_client(routes: dict[str, tuple[int, dict[str, str], str]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in routes:
            status_code, headers, body = routes[url]
            return httpx.Response(status_code=status_code, headers=headers, text=body)
        return httpx.Response(status_code=404, text="Not Found")

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetcher_refuses_url_disallowed_by_robots() -> None:
    client = _build_mock_client(
        {
            "https://example.com/robots.txt": (
                200,
                {"Content-Type": "text/plain"},
                "User-agent: *\nDisallow: /private/\n",
            ),
            "https://example.com/private/data": (
                200,
                {"Content-Type": "text/html"},
                "<html><body>Secret</body></html>",
            ),
        }
    )
    fetcher = GuardedFetcher(
        domain_allowlist=["example.com"],
        max_pages=5,
        delay=0.0,
        http_client=client,
    )

    res = fetcher.fetch("https://example.com/private/data")
    assert res.status == "blocked_by_robots"
    assert fetcher.blocked_by_robots_count == 1
    assert fetcher.pages_fetched == 0


def test_fetcher_refuses_off_domain_urls() -> None:
    client = _build_mock_client(
        {
            "https://example.com/robots.txt": (404, {}, ""),
            "https://otherdomain.com/about": (200, {"Content-Type": "text/html"}, "<html>hi</html>"),
            "https://notexample.com/about": (200, {"Content-Type": "text/html"}, "<html>hi</html>"),
        }
    )
    fetcher = GuardedFetcher(
        domain_allowlist=["www.example.com"],
        max_pages=5,
        delay=0.0,
        http_client=client,
    )

    res1 = fetcher.fetch("https://otherdomain.com/about")
    res2 = fetcher.fetch("https://notexample.com/about")
    assert res1.status == "error"
    assert "Off-domain" in (res1.error_message or "")
    assert res2.status == "error"
    assert fetcher.pages_fetched == 0

    # Subdomains of allowed domain are permitted.
    assert fetcher.is_domain_allowed("https://blog.example.com/post")
    assert fetcher.is_domain_allowed("https://example.com/")


def test_fetcher_stops_after_page_budget_exhausted() -> None:
    client = _build_mock_client(
        {
            "https://example.com/robots.txt": (404, {}, ""),
            "https://example.com/": (200, {"Content-Type": "text/html"}, "<html>Home</html>"),
            "https://example.com/about": (200, {"Content-Type": "text/html"}, "<html>About</html>"),
            "https://example.com/pricing": (200, {"Content-Type": "text/html"}, "<html>Pricing</html>"),
        }
    )
    fetcher = GuardedFetcher(
        domain_allowlist=["example.com"],
        max_pages=2,
        delay=0.0,
        http_client=client,
    )

    assert fetcher.fetch("https://example.com/").status == "ok"
    assert fetcher.fetch("https://example.com/about").status == "ok"
    assert fetcher.pages_fetched == 2

    with pytest.raises(BudgetExhausted):
        fetcher.fetch("https://example.com/pricing")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "https://example.com/login",
        "https://example.com/user/signin",
        "https://example.com/signup",
        "https://example.com/cart",
        "https://example.com/checkout",
        "https://example.com/admin/panel",
        "https://example.com/account",
        "https://example.com/wp-admin/index.php",
        "mailto:hello@example.com",
        "tel:+1234567890",
        "javascript:void(0)",
        "https://example.com/brochure.pdf",
        "https://example.com/archive.zip",
        "https://example.com/installer.exe",
        "https://example.com/logo.png",
        "https://example.com/hero.jpg",
        "https://example.com/demo.mp4",
    ],
)
def test_fetcher_blocks_disallowed_url_patterns(blocked_url: str) -> None:
    client = _build_mock_client({"https://example.com/robots.txt": (404, {}, "")})
    fetcher = GuardedFetcher(
        domain_allowlist=["example.com"],
        max_pages=5,
        delay=0.0,
        http_client=client,
    )

    res = fetcher.fetch(blocked_url)
    assert res.status == "error"
    assert fetcher.pages_fetched == 0


def test_fetcher_skips_non_html_and_handles_403_gracefully() -> None:
    client = _build_mock_client(
        {
            "https://example.com/robots.txt": (404, {}, ""),
            "https://example.com/api/data": (200, {"Content-Type": "application/json"}, '{"ok": true}'),
            "https://example.com/protected": (403, {"Content-Type": "text/html"}, "Forbidden"),
            "https://example.com/redirect-out": (
                302,
                {"Location": "https://evil.com/phish"},
                "",
            ),
        }
    )
    fetcher = GuardedFetcher(
        domain_allowlist=["example.com"],
        max_pages=5,
        delay=0.0,
        http_client=client,
    )

    non_html = fetcher.fetch("https://example.com/api/data")
    assert non_html.status == "skipped"

    forbidden = fetcher.fetch("https://example.com/protected")
    assert forbidden.status == "error"
    assert forbidden.status_code == 403

    redirect_out = fetcher.fetch("https://example.com/redirect-out")
    assert redirect_out.status == "error"
    assert "Redirect blocked" in (redirect_out.error_message or "")
