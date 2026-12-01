"""Unit tests for URL normalization and link collection."""

import httpx

from app.research.fetcher import GuardedFetcher
from app.research.links import collect_links, normalize_url


def test_normalize_url_strips_fragments_trailing_slashes_and_utm_params() -> None:
    u1 = normalize_url("https://Example.COM/about/#team")
    u2 = normalize_url("https://example.com/about/?utm_source=google&utm_medium=cpc")
    u3 = normalize_url("/about?fbclid=123&page=2#top", base_url="https://example.com")

    assert u1 == "https://example.com/about"
    assert u2 == "https://example.com/about"
    assert u3 == "https://example.com/about?page=2"
    assert normalize_url("https://example.com/") == "https://example.com/"
    assert normalize_url("https://example.com") == "https://example.com/"
    assert normalize_url("mailto:hi@example.com") is None


def test_collect_links_extracts_homepage_and_sitemap_index_with_dedup() -> None:
    routes = {
        "https://example.com/robots.txt": (
            200,
            {"Content-Type": "text/plain"},
            "User-agent: *\nAllow: /\nSitemap: https://example.com/custom-sitemap.xml\n",
        ),
        "https://example.com/": (
            200,
            {"Content-Type": "text/html"},
            """
            <html><body>
              <a href="/about/#story">About Us</a>
              <a href="/about/?utm_source=nav">About Duplicate</a>
              <a href="https://example.com/pricing">Pricing</a>
              <a href="/login">Login</a>
              <a href="https://external.org/partner">External</a>
            </body></html>
            """,
        ),
        "https://example.com/custom-sitemap.xml": (
            200,
            {"Content-Type": "application/xml"},
            """<?xml version="1.0" encoding="UTF-8"?>
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>https://example.com/sitemap-pages.xml</loc></sitemap>
            </sitemapindex>
            """,
        ),
        "https://example.com/sitemap-pages.xml": (
            200,
            {"Content-Type": "application/xml"},
            """<?xml version="1.0" encoding="UTF-8"?>
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>https://example.com/about/</loc></url>
              <url><loc>https://example.com/customers</loc></url>
              <url><loc>https://example.com/blog/launch?utm_campaign=x</loc></url>
            </urlset>
            """,
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in routes:
            code, headers, body = routes[url]
            return httpx.Response(status_code=code, headers=headers, text=body)
        return httpx.Response(status_code=404, text="Not Found")

    fetcher = GuardedFetcher(
        domain_allowlist=["example.com"],
        max_pages=10,
        delay=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    home_res, candidates = collect_links("https://example.com/", fetcher)
    assert home_res.status == "ok"

    urls = [c.url for c in candidates]
    assert urls == [
        "https://example.com/about",
        "https://example.com/pricing",
        "https://example.com/customers",
        "https://example.com/blog/launch",
    ]
    # Prefer homepage entry (with anchor text) when URL is in both homepage and sitemap.
    assert candidates[0].source == "homepage"
    assert candidates[0].anchor_text == "About Us"
    assert candidates[2].source == "sitemap"
