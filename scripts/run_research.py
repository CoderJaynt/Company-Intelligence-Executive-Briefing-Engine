"""CLI entry point for Signal Stack research.

Usage:
    python -m scripts.run_research --name "Acme Corp" --url "https://acme.example.com"
"""

import argparse
import json
import logging
import os
from pathlib import Path

from app.research.pipeline import run_research
from app.config import check_llm_configured, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Signal Stack research for a company.")
    parser.add_argument("--name", required=True, help="Company name")
    parser.add_argument("--url", required=True, help="Company website URL (including scheme)")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM calls (offline mode)")
    args = parser.parse_args()
    require_llm = not args.no_llm

    try:
        # Load settings.
        settings = get_settings()
        # Validate Gemini key only if LLM is required.
        if require_llm:
            check_llm_configured(settings)
        summary = run_research(company_name=args.name, website_url=args.url, settings=settings, require_llm=require_llm)
    except Exception as exc:
        logger.error("Research failed: %s", exc)
        raise

    # Human‑readable console summary
    print("\n=== Research Summary ===")
    print(f"Company: {summary['company']}")
    print(f"Website: {summary['website']}")
    print(f"Pages fetched: {summary['pages_fetched']}")
    print(f"Blocked by robots: {summary['pages_blocked_by_robots']}")
    print(f"Budget exhausted: {summary['budget_exhausted']}")
    print("\nProfile facts grouped by status:")
    for fact in summary["profile_facts"]:
        status = fact["status"]
        field = fact["field"]
        value = fact["value"]
        src = fact.get("source_url") or "(none)"
        print(f"- [{status.upper()}] {field}: {value} (source: {src})")

    # Write JSON profile to output/<domain>_profile.json
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    domain = args.url.split("//", 1)[-1].split("/", 1)[0].replace("www.", "")
    out_path = output_dir / f"{domain}_profile.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"company": args.name, "website": str(args.url), "facts": summary["profile_facts"]},
            f,
            indent=2,
            default=str,
        )
    print(f"\nProfile written to {out_path}")


if __name__ == "__main__":
    main()
