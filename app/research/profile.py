"""LLM-powered company profile builder with code-enforced evidence verification."""

import logging
import re
from typing import Optional

from rapidfuzz import fuzz

from app.llm.client import LLMClient
from app.research.links import normalize_url
from app.schemas import ExtractedDocument, ProfileExtractionResponse, ProfileFactItem

logger = logging.getLogger(__name__)

REQUIRED_PROFILE_FIELDS: list[str] = [
    "business_overview",
    "products_services",
    "customer_segments",
    "target_geography",
    "positioning",
    "pricing_model",
    "business_model_revenue_streams",
    "notable_customers_or_partners",
    "recent_news_or_activity",
    "likely_competitor_categories",
    "key_unknowns_to_ask_founder",
]

PROFILE_SYSTEM_PROMPT = """You are a senior company intelligence analyst building a strictly evidence-grounded company profile.
You will receive ONLY pages fetched from the company's website and optional web search snippets, each labelled with its URL and source_type.

REQUIRED FIELDS (return one entry for each):
1. business_overview
2. products_services
3. customer_segments
4. target_geography
5. positioning
6. pricing_model
7. business_model_revenue_streams
8. notable_customers_or_partners
9. recent_news_or_activity
10. likely_competitor_categories (inferred category/competitor types allowed as "assumption")
11. key_unknowns_to_ask_founder (bulleted/semicolon-separated list of important gaps for a founder interview)

STRICT GROUNDING RULES:
- Use ONLY the provided documents. Never fabricate or extrapolate facts from outside memory.
- status = "verified": ONLY when explicitly supported by the provided text. MUST include:
  * "source_url": exact URL from the provided documents
  * "evidence_snippet": a verbatim quote copied directly from that document's text
  Prefer "company_site" pages over "web_search" snippets for verified facts ("web_search" is weaker context).
- status = "assumption": when logically inferred from the text (e.g. revenue model or likely_competitor_categories) or derived from weak/ambiguous signals.
- status = "unknown": when the provided documents do not contain enough information. Set "value" to "unknown" and do NOT guess.

Return valid JSON matching:
{
  "facts": [
    {
      "field": "<field_name>",
      "value": "<concise factual summary or 'unknown'>",
      "status": "verified" | "assumption" | "unknown",
      "source_url": "<exact URL or null>",
      "evidence_snippet": "<verbatim quote or null>"
    }
  ]
}"""


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_evidence_snippet(snippet: str, document_text: str) -> bool:
    """Verify that an evidence snippet appears in the source document text (whitespace/case-insensitive, fuzzy-tolerant)."""
    norm_snippet = _normalize_text(snippet)
    norm_doc = _normalize_text(document_text)
    if not norm_snippet or not norm_doc:
        return False

    if norm_snippet in norm_doc:
        return True

    # Require exact normalized substring for very short snippets to avoid false fuzzy positives.
    if len(norm_snippet) < 15:
        return False

    score = fuzz.partial_ratio(norm_snippet, norm_doc)
    return score >= 85.0


def validate_and_enforce_facts(
    facts: list[ProfileFactItem],
    documents: list[ExtractedDocument],
) -> list[ProfileFactItem]:
    """Enforce grounding rules in code: downgrade any 'verified' fact lacking valid source_url or matching evidence."""
    docs_by_url: dict[str, ExtractedDocument] = {}
    docs_by_norm_url: dict[str, ExtractedDocument] = {}
    for doc in documents:
        if doc.status == "ok" and doc.text:
            url_str = str(doc.url)
            docs_by_url[url_str] = doc
            norm = normalize_url(url_str)
            if norm and norm not in docs_by_norm_url:
                docs_by_norm_url[norm] = doc

    enforced: list[ProfileFactItem] = []
    seen_fields: set[str] = set()

    for fact in facts:
        item = fact.model_copy()
        if item.status == "verified":
            matched_doc: Optional[ExtractedDocument] = None
            if item.source_url:
                src_url_str = str(item.source_url)
                matched_doc = docs_by_url.get(src_url_str)
                if matched_doc is None:
                    norm_src = normalize_url(src_url_str)
                    if norm_src:
                        matched_doc = docs_by_norm_url.get(norm_src)
                        if matched_doc is not None:
                            item.source_url = matched_doc.url

            if matched_doc is None:
                logger.warning(
                    "Downgrading fact '%s' from 'verified' to 'assumption': invalid or missing source_url (%s).",
                    item.field,
                    item.source_url,
                )
                item.status = "assumption"
            elif not item.evidence_snippet:
                logger.warning(
                    "Downgrading fact '%s' from 'verified' to 'assumption': missing evidence_snippet.",
                    item.field,
                )
                item.status = "assumption"
            elif not verify_evidence_snippet(item.evidence_snippet, matched_doc.text):
                logger.warning(
                    "Downgrading fact '%s' from 'verified' to 'assumption': evidence_snippet not found in %s.",
                    item.field,
                    matched_doc.url,
                )
                item.status = "assumption"

        elif item.status == "unknown":
            if not item.value.strip():
                item.value = "unknown"
            item.source_url = None
            item.evidence_snippet = None

        enforced.append(item)
        seen_fields.add(item.field)

    for required_field in REQUIRED_PROFILE_FIELDS:
        if required_field not in seen_fields:
            enforced.append(
                ProfileFactItem(
                    field=required_field,
                    value="unknown",
                    status="unknown",
                    source_url=None,
                    evidence_snippet=None,
                )
            )

    return enforced


def build_profile(
    company_name: str,
    documents: list[ExtractedDocument],
    llm_client: LLMClient,
) -> list[ProfileFactItem]:
    """Build and verify a structured company profile solely from fetched documents."""
    usable_docs = [d for d in documents if d.status == "ok" and d.text.strip()]
    if not usable_docs:
        logger.warning("No usable documents available for %s; returning unknown profile.", company_name)
        return [
            ProfileFactItem(field=field, value="unknown", status="unknown")
            for field in REQUIRED_PROFILE_FIELDS
        ]

    # Place company_site documents before web_search snippets so primary evidence appears first.
    ordered_docs = sorted(usable_docs, key=lambda d: 0 if d.source_type == "company_site" else 1)

    doc_blocks: list[str] = []
    for doc in ordered_docs:
        doc_blocks.append(
            f"=== DOCUMENT ===\n"
            f"URL: {doc.url}\n"
            f"SOURCE_TYPE: {doc.source_type}\n"
            f"TITLE: {doc.title or '(untitled)'}\n"
            f"TEXT:\n{doc.text}\n"
        )

    user_prompt = (
        f"Company Name: {company_name}\n"
        f"Total Documents Provided: {len(ordered_docs)}\n\n"
        + "\n".join(doc_blocks)
    )

    response = llm_client.complete_json(
        system=PROFILE_SYSTEM_PROMPT,
        user=user_prompt,
        schema=ProfileExtractionResponse,
        model="main",
    )
    return validate_and_enforce_facts(response.facts, ordered_docs)
