"""CLI script to display and export the merged Company Intelligence Profile.

Usage:
    python -m scripts.show_profile --company-id 1
"""

from __future__ import annotations

import argparse

from app.db import get_session_factory
from app.interview.profile_view import export_company_profile_json, get_company_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Display merged Company Intelligence Profile.")
    parser.add_argument("--company-id", type=int, required=True, help="Company ID")
    args = parser.parse_args()

    SessionFactory = get_session_factory()
    with SessionFactory() as session:
        profile = get_company_profile(args.company_id, session=session)
        out_path = export_company_profile_json(args.company_id, session=session)

    comp = profile["company"]
    print(f"\n=== Merged Company Intelligence Profile: {comp['name']} (id={comp['id']}) ===")
    print(f"Website: {comp['website_url']} | Domain: {comp['domain']}")

    print("\n--- Website Facts (grouped by origin) ---")
    by_origin: dict[str, list[dict]] = {}
    for wf in profile["website_facts"]:
        by_origin.setdefault(wf["origin"], []).append(wf)
    for origin in ("website_verified", "founder_edited", "website_assumption", "unknown"):
        items = by_origin.get(origin, [])
        if not items:
            continue
        print(f"\n[{origin}]")
        for item in items:
            src_url = item["source"].get("url") or "(none)"
            print(
                f"  - (id={item['id']}) {item['field']}: {item['value']} "
                f"(source={src_url}, updated={item['last_updated']})"
            )

    print("\n--- Founder Facts [founder_stated] ---")
    if not profile["founder_facts"]:
        print("  (none)")
    else:
        for ff in profile["founder_facts"]:
            src = ff["source"]
            print(
                f"  - (id={ff['id']}) [{ff['category']}] {ff['value']} "
                f"(qa_id={src['qa_id']}, quote=\"{src['quote']}\", updated={ff['last_updated']})"
            )

    print("\n--- Conflicts ---")
    if not profile["conflicts"]:
        print("  (none)")
    else:
        for c in profile["conflicts"]:
            print(
                f"  - Founder fact #{c['founder_fact_id']} vs Website fact #{c['profile_fact_id']} "
                f"({c['profile_field']}): {c['conflict_note']}"
            )

    iv = profile["interview"]
    print(
        f"\n--- Interview Coverage (session={iv['session_id']}, status={iv['status']}, "
        f"questions={iv['questions_asked']}/{iv['question_limit']}) ---"
    )
    for area_key, info in iv["coverage"].items():
        print(f"  - {info['label']} ({area_key}): {info['status']}")

    gaps = profile["gaps"]
    print("\n--- Explicit Gaps ---")
    print("  Unknown website fields:")
    if not gaps["unknown_profile_fields"]:
        print("    (none)")
    for g in gaps["unknown_profile_fields"]:
        print(f"    - {g['field']}")

    print("  Skipped interview areas:")
    if not gaps["skipped_areas"]:
        print("    (none)")
    for s in gaps["skipped_areas"]:
        print(f"    - {s['label']} ({s['area']})")

    print("  Uncovered interview areas:")
    if not gaps["uncovered_areas"]:
        print("    (none)")
    for u in gaps["uncovered_areas"]:
        print(f"    - {u['label']} ({u['area']})")

    print("  Partially covered interview areas:")
    if not gaps["partially_covered_areas"]:
        print("    (none)")
    for p in gaps["partially_covered_areas"]:
        print(f"    - {p['label']} ({p['area']})")

    print(f"\nMerged profile written to {out_path}")


if __name__ == "__main__":
    main()
