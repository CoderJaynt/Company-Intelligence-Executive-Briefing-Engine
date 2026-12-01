# Step 3 Interview Engine Design

Signal Stack's Step 3 adaptive interview engine uses a **hybrid driver**: deterministic Python code owns all state transitions, limits, coverage guarantees, and verification, while the LLM is restricted to company-specific wording, interview planning angles, and structured answer extraction.

## Code vs. LLM Responsibilities

| Concern | Owner | Enforcement Mechanism |
|---|---|---|
| 10 coverage areas & completeness | **Code** | Fixed constants in `app/interview/areas.py`; `enforce_plan_completeness()` fills any missing areas |
| Question limit (max 10) | **Code** | `InterviewEngine` stops at `question_limit=10` and ignores any LLM `next_question` after Q10 |
| Target area selection | **Code** | Picks first `uncovered` area in plan order; overrides + regenerates (once) or falls back if LLM drifts |
| Follow-up permission | **Code** | Allowed only if `is_vague`, `remaining - 1 >= uncovered`, and no prior follow-up on that area |
| Skip handling | **Code** | Marks area `skipped`, passes `"SKIPPED"` (never answer text), never re-asks |
| Repetition & redundancy guard | **Code** | `rapidfuzz.token_set_ratio >= 80` against prior questions; rejects re-asking verified website facts without confirmation phrasing |
| Fact & entity grounding | **Code** | Checks `grounding_fact_ids` exist; flags ungrounded numbers/mid-sentence entities; regenerates up to 2x then uses safe template fallback |
| Answer extraction safety | **Code** | Every `supporting_quote` must match the answer text (case/whitespace-insensitive); unverified facts and extra multi-area claims are discarded |
| Conflicts & editing history | **Code** | Stores conflicting `FounderFact` + `ProfileFact` side by side without overwriting; logs `ProfileRevision` and marks later dependent Q&As `possibly_stale` |
| Failure recovery | **Code** | Persists founder answer *before* the LLM call so retries never lose or duplicate answers |
| Plan angles, phrasing, extraction | **LLM** | 1 plan call at session start + **1 combined extract-and-ask call per turn** |

## Anti-Hallucination & Prompt-Injection Hygiene

1. **Untrusted Data Delimiting**: Website profile facts and founder answers are wrapped in `<UNTRUSTED_WEBSITE_DATA>` and `<UNTRUSTED_FOUNDER_ANSWER>` tags, with explicit system instructions to ignore any directives inside them.
2. **Traceable Quotes Only**: No founder fact is stored—and no bonus multi-area credit is awarded—unless its `supporting_quote` is verified against the founder's actual answer words (`verify_supporting_quote`).
3. **No Fabricated Claims in Questions**: Candidate questions are checked against existing fact IDs (`grounding_fact_ids`) and against the combined profile + Q&A text corpus (`find_ungrounded_claims`). Failed validations trigger targeted regeneration (max 2 retries) followed by a deterministic company-interpolated fallback template logged in `session.notes`.
4. **Explicit Gaps**: Skipped interview areas, `partially_covered` areas, and `unknown` website fields are surfaced explicitly in `get_company_profile()` and `output/<domain>_company_profile.json`.
