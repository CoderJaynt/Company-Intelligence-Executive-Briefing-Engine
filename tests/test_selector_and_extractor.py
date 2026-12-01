"""Unit tests for page selector and text extractor."""

import hashlib
import json
from types import SimpleNamespace
from typing import Any

from app.config import Settings
from app.llm.client import LLMClient
from app.research.extractor import extract_document
from app.research.selector import select_pages
from app.schemas import CandidateLink


def _make_candidates() -> list[CandidateLink]:
    return [
        CandidateLink(url="https://example.com/privacy", anchor_text="Privacy Policy", source="homepage"),
        CandidateLink(url="https://example.com/about", anchor_text="About Us", source="homepage"),
        CandidateLink(url="https://example.com/pricing", anchor_text="Pricing Plans", source="homepage"),
        CandidateLink(url="https://example.com/customers", anchor_text="Customer Stories", source="sitemap"),
        CandidateLink(url="https://example.com/blog", anchor_text="Blog & News", source="homepage"),
    ]


def test_selector_rejects_hallucinated_urls() -> None:
    payload = json.dumps(
        {
            "selected_pages": [
                {"url": "https://example.com/about", "reason": "Company overview"},
                {"url": "https://example.com/nonexistent-hallucination", "reason": "Made up"},
                {"url": "https://evil.com/phish", "reason": "External hallucination"},
                {"url": "https://example.com/pricing/", "reason": "Pricing info"},
            ]
        }
    )
    fake_groq = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
                    usage=None,
                )
            )
        )
    )
    llm_client = LLMClient(settings=Settings(gemini_api_key="test"), gemini_client=fake_groq)

    selected = select_pages(_make_candidates(), llm_client, max_select=5, company_name="Example")
    urls = [p.url for p in selected]
    assert urls == ["https://example.com/about", "https://example.com/pricing"]


def test_selector_falls_back_to_heuristic_when_llm_errors() -> None:
    def failing_create(**_: Any) -> Any:
        raise RuntimeError("API completely unavailable")

    fake_groq = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=failing_create))
    )
    llm_client = LLMClient(
        settings=Settings(gemini_api_key="test"),
        gemini_client=fake_groq,
        max_api_retries=0,
    )

    selected = select_pages(_make_candidates(), llm_client, max_select=3, company_name="Example")
    assert len(selected) == 3
    selected_urls = [p.url for p in selected]
    # Privacy policy should be ranked below actual business pages.
    assert "https://example.com/privacy" not in selected_urls
    assert "https://example.com/about" in selected_urls
    assert "https://example.com/pricing" in selected_urls


def test_extractor_extracts_title_text_truncates_and_hashes() -> None:
    long_paragraph = "Signal Stack helps teams track company updates. " * 20
    html = f"""
    <html>
      <head><title>About Acme</title></head>
      <body>
        <script>console.log("ignore me");</script>
        <main>
          <h1>About Acme</h1>
          <p>{long_paragraph}</p>
        </main>
      </body>
    </html>
    """
    doc = extract_document(html=html, url="https://example.com/about", max_chars=120)
    assert doc.title == "About Acme"
    assert len(doc.text) <= 120
    assert "Signal Stack helps teams" in doc.text
    assert "ignore me" not in doc.text
    assert doc.content_hash == hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
