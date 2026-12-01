"""Research pipeline orchestrating the Signal Stack flow for a single company.

It creates a Company row, runs link collection, selects pages, fetches & extracts them,
(optionally runs DuckDuckGo searches), builds the profile, stores all results,
and records a ResearchRun entry.
"""

import datetime as _dt
import json
import logging
import os
from pathlib import Path
from typing import List

from sqlalchemy.orm import Session

from app.config import Settings, get_settings, check_llm_configured
from app.db import get_session_factory
from app.llm.client import LLMClient
from app.models import Company, Document, ProfileFact, ResearchRun
from app.research.fetcher import GuardedFetcher, BudgetExhausted
from app.research.links import collect_links
from app.research.selector import select_pages
from app.research.extractor import extract_document
from app.research.profile import build_profile
from app.schemas import CandidateLink, ExtractedDocument, ProfileFactItem

logger = logging.getLogger(__name__)


def _ensure_company(session: Session, name: str, website_url: str) -> Company:
    domain = website_url.split("//", 1)[-1].split("/", 1)[0].lower().lstrip("www.")
    same_domain = session.query(Company).filter_by(domain=domain).first()
    if same_domain is not None:
        logger.warning(
            "Company with domain '%s' already exists (id=%s, name='%s').",
            domain,
            same_domain.id,
            same_domain.name,
        )
    same_name_diff_domain = (
        session.query(Company)
        .filter(Company.name == name, Company.domain != domain)
        .first()
    )
    if same_name_diff_domain is not None:
        logger.warning(
            "Company with name '%s' already exists with a different domain '%s' (id=%s vs new '%s').",
            name,
            same_name_diff_domain.domain,
            same_name_diff_domain.id,
            domain,
        )

    company = session.query(Company).filter_by(name=name, website_url=website_url).first()
    if not company:
        company = Company(name=name, website_url=website_url, domain=domain)
        session.add(company)
        session.flush()  # populate company.id
    return company


def _store_document(session: Session, company_id: int, doc: ExtractedDocument) -> None:
    # Convert ISO string to datetime.
    fetched_at = _dt.datetime.fromisoformat(doc.fetched_at)
    url_str = str(doc.url)

    # Skip insert if a document with this URL already exists (re-run safety).
    existing = session.query(Document).filter_by(url=url_str).first()
    if existing:
        logger.debug("Document already stored, skipping: %s", url_str)
        return

    db_doc = Document(
        company_id=company_id,
        url=url_str,
        title=doc.title,
        text=doc.text,
        content_hash=doc.content_hash,
        fetched_at=fetched_at,
        status=doc.status,
        error_message=doc.error_message,
        source_type=doc.source_type,
    )
    session.add(db_doc)



def _store_profile_facts(session: Session, company_id: int, facts: List[ProfileFactItem]) -> None:
    for fact in facts:
        existing = session.query(ProfileFact).filter_by(company_id=company_id, field=fact.field).first()
        src_url = str(fact.source_url) if fact.source_url else None
        if existing:
            existing.value = fact.value
            existing.status = fact.status
            existing.source_url = src_url
            existing.evidence_snippet = fact.evidence_snippet
        else:
            db_fact = ProfileFact(
                company_id=company_id,
                field=fact.field,
                value=fact.value,
                status=fact.status,
                source_url=src_url,
                evidence_snippet=fact.evidence_snippet,
            )
            session.add(db_fact)


def run_research(
    company_name: str,
    website_url: str,
    settings: Settings | None = None,
    require_llm: bool = True,
) -> dict:
    """Execute the full research pipeline for a single company.

    Returns a dictionary with a summary that the CLI can pretty‑print.
    """
    settings = settings or get_settings()
    check_llm_configured(settings, require_llm)

    SessionFactory = get_session_factory()
    llm_client = LLMClient(settings=settings)
    fetcher = GuardedFetcher(
        domain_allowlist=[website_url.split("//", 1)[-1].split("/", 1)[0]],
        max_pages=settings.max_pages_per_research,
        delay=settings.request_delay_seconds,
        user_agent=settings.user_agent,
        timeout=settings.request_timeout_seconds,
    )

    with SessionFactory() as session:
        # 1️⃣ Create or fetch the company row.
        company = _ensure_company(session, company_name, website_url)
        run = ResearchRun(company_id=company.id, status="running")
        session.add(run)
        session.flush()
        started_at = _dt.datetime.now(_dt.timezone.utc)
        logger.info("Research run %s started for %s", run.id, company_name)

        try:
            # 2️⃣ Link collection (homepage + sitemap)
            try:
                homepage_result, candidates = collect_links(website_url, fetcher)
            except Exception as exc:
                logger.exception("Failed during link collection: %s", exc)
                run.status = "failed"
                run.finished_at = _dt.datetime.now(_dt.timezone.utc)
                session.commit()
                raise

            # 3️⃣ Page selection – we reserve one slot for the homepage if it succeeded.
            max_select = max(0, settings.max_pages_per_research - 1)
            selected_pages = select_pages(candidates, llm_client, max_select, company_name=company_name)

            # 4️⃣ Fetch & extract selected pages.
            extracted_docs: List[ExtractedDocument] = []
            for sel in selected_pages:
                try:
                    fr = fetcher.fetch(sel.url)
                    if fr.status != "ok" or not fr.html:
                        logger.warning("Page %s could not be fetched (status=%s)", sel.url, fr.status)
                        continue
                    doc = extract_document(fr.html, fr.final_url or sel.url, max_chars=settings.max_chars_per_page)
                    # Attach the real company ID now.
                    doc.company_id = company.id
                    extracted_docs.append(doc)
                    _store_document(session, company.id, doc)
                except BudgetExhausted:
                    logger.info("Page budget exhausted while fetching selected pages.")
                    break
                except Exception as exc:
                    logger.exception("Error processing page %s: %s", sel.url, exc)
                    continue

            # 5️⃣ Optional DuckDuckGo searches (placeholder).
            # For brevity we skip the search implementation now; placeholder for future.

            # 6️⃣ Build the profile using the LLM.
            profile_facts = build_profile(company_name, extracted_docs, llm_client)
            _store_profile_facts(session, company.id, profile_facts)

            # 7️⃣ Finalise run record on success.
            run.finished_at = _dt.datetime.now(_dt.timezone.utc)
            run.status = "completed"
            run.pages_fetched = fetcher.pages_fetched
            session.commit()
        except Exception as exc:
            # Roll back dirty/failed transaction first so we can update the run record
            session.rollback()
            logger.exception("Research run %s failed: %s", run.id, exc)
            run = session.query(ResearchRun).filter_by(id=run.id).first()
            if run:
                run.finished_at = _dt.datetime.now(_dt.timezone.utc)
                run.status = "failed"
                run.notes = str(exc)
                if hasattr(fetcher, "pages_fetched"):
                    run.pages_fetched = fetcher.pages_fetched
                session.commit()
            raise

        # 8️⃣ Prepare a summary dict.
        summary = {
            "company": company_name,
            "website": website_url,
            "pages_fetched": fetcher.pages_fetched,
            "pages_blocked_by_robots": fetcher.blocked_by_robots_count,
            "budget_exhausted": fetcher.pages_fetched >= settings.max_pages_per_research,
            "profile_facts": [fact.model_dump(mode="json") for fact in profile_facts],
        }
        return summary
