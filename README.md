# Signal Stack

Company Intelligence & Executive Briefing Engine (Steps 1–3).

## Quick Setup & Database

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (check Google AI Studio for current model names).
2. Optional LLM reliability & interview settings in `.env`:
   - `LLM_MODEL_FALLBACKS` — comma-separated ordered Gemini fallback models (after 2 consecutive `503` overload errors on a model, the client switches to the next fallback model)
   - `LLM_MAX_TOTAL_WAIT_SECONDS=60` — maximum total backoff wait per LLM call (honoring `Retry-After` within the cap)
   - `GROQ_API_KEY` (optional) — if set, enables Groq (`GROQ_MODEL_MAIN` / `GROQ_MODEL_FAST`) as a last-resort fallback provider when Gemini models are exhausted
   - `INTERVIEW_MIN_ANSWER_WORDS=4` — minimum word count before triggering a clarification prompt
   - `EXAMPLE_ANSWER_SIMILARITY_THRESHOLD=85` — `rapidfuzz` `token_set_ratio` threshold to detect pasted `example_answer` text
3. Activate your virtual environment and install dependencies.
4. Database (`signal_stack.db`) tables and new columns (such as `copied_from_example`) are created automatically via `init_db()` / `ensure_schema()`. To reset the database cleanly, delete `signal_stack.db` and re-run Step 2 research.

## Step 2: Website Research

```bash
python -m scripts.run_research --name "MeetUniversity" --url "https://www.meetuniversity.com"
```

List companies stored in SQLite along with their research profile and interview status:

```bash
python -m scripts.list_companies
```

Preview or permanently delete a company and all its related records (`documents`, `profile_facts`, `research_runs`, `interview_sessions`, `interview_qa`, `founder_facts`, `profile_revisions`):

```bash
# Dry run (prints row counts only)
python -m scripts.delete_company --company-id 2

# Confirm deletion
python -m scripts.delete_company --company-id 2 --yes
```

## Step 3: Adaptive Founder Interview & Merged Profile

### Running an Interview

Start or resume an interactive interview for a researched company:

```bash
python -m scripts.run_interview --company-id 1
```

Interactive commands and skip phrases available at each question prompt:
- `/skip` (or typing `skip`, `pass`, `skip this`, `skip it`) — mark the current coverage area as `skipped` and advance (never re-asked, never sent to the LLM)
- `/why` — show why this question is asked and which profile/founder fact IDs ground it
- `/status` — display current counts (`covered`, `partially_covered`, `skipped`, `uncovered`) summing to 10 and per-area status
- `/history` — display all Q&As in the session with `qa_id`, status, area, flags, and answer preview
- `/quit` — pause and save the session (`in_progress`); running the same command again resumes automatically
- Any unknown `/...` command prints command help and is never saved as an answer.

Short (`< 4` words by default), filler (`idk`, `not sure`, `yes`, `no`, `ok`, `later`, `n/a`), or pasted-example answers (`token_set_ratio >= 85` against `example_answer`) trigger a clarification prompt **without calling the LLM or consuming question budget**, offering:
- `(a)` add more detail / rewrite in your own words
- `(b)` skip the question
- `(c)` submit as is (saves the answer with `is_vague=true`—and `copied_from_example=true` if copied—creates no founder facts, and leaves the area `uncovered`; an area is never marked `covered` without at least one quote-verified founder fact)

If the AI service experiences an outage mid-interview, your answer or skip is already saved in SQLite before the LLM call; the CLI prints `"Thinking..."` during calls and lets you press `Enter` to retry generating the next question (without duplicating or losing your answer/skip) or type `/quit` to pause and resume later.

To abandon an existing `in_progress` session and start fresh:

```bash
python -m scripts.run_interview --company-id 1 --new
```

### Non-Interactive Runs (`--answers-file`)

Pass a JSON file containing a flat array of answer strings. Use `"SKIP"` (or `"pass"`, `"skip this"`, etc.) to skip a question:

```json
[
  "We generate 80% of revenue from annual SaaS subscriptions and 20% from implementation fees.",
  "SKIP",
  "Our main buyers are regional logistics directors facing compliance audits."
]
```

Run with:

```bash
python -m scripts.run_interview --company-id 1 --answers-file answers.json
```

### Follow-Ups, the 10-Question Limit, and Slack (Known Limitation)

- Every interview has a hard cap of **10 total questions** (including follow-ups and skips) across **10 fixed generic coverage areas**.
- Follow-ups count toward the 10-question limit and are permitted **only** when:
  1. The founder's answer is marked `is_vague = true`, AND
  2. `remaining_questions - 1 >= uncovered_areas_after_this_answer` (there is spare budget / slack), AND
  3. No follow-up has already been asked for that area.
- **Known limitation (slack)**: Because there are 10 areas and at most 10 questions, initial slack is `0`. Slack arises *only* when a rich answer genuinely covers multiple areas at once (reported by extraction and verified by a supporting quote in the founder's words). If every answer covers only its single target area, no follow-ups can occur without sacrificing coverage of another area, so code strictly prioritizes covering all 10 areas first.

### Viewing Q&A IDs, Merged Profile & Editing Answers

List Q&A rows and find the `qa_id` you want to edit:

```bash
python -m scripts.list_qa --company-id 1
```

Example output:
```text
Session #1 [status=in_progress, limit=10]
  - qa_id=1 | order=1 | status=answered | area=business_lines_revenue | is_followup=False | possibly_stale=False | answer=We charge counseling service fees and university partner commissions.
  - qa_id=2 | order=2 | status=asked | area=top_customer_segments | is_followup=False | possibly_stale=False | answer=(unanswered)
```

Edit an existing founder answer using its `qa_id` (records a `profile_revisions` row, supersedes prior facts from that Q&A, re-extracts that single answer in one LLM call, recomputes coverage, and flags later dependent Q&As as `possibly_stale` without regenerating them):

```bash
python -m scripts.edit_answer --company-id 1 --qa-id 1 --text "We discontinued university commissions and charge flat student advisory packages only."
```

Display the merged Company Intelligence Profile (website facts with origins, founder-stated facts, conflicts, explicit gaps, and coverage) and export `output/<domain>_company_profile.json`:

```bash
python -m scripts.show_profile --company-id 1
```

Website-derived `ProfileFact` rows can also be edited programmatically via `InterviewEngine.edit_profile_fact(fact_id, new_value, reason)`, which preserves the old value in `profile_revisions` and marks the fact status as `founder_edited`.

## Running Tests

Offline unit tests (mocked LLM, temporary SQLite, no network):

```bash
python -m pytest -q
```

Live integration test (requires network + valid `GEMINI_API_KEY` in `.env`):

```bash
python -m pytest -m integration -v
```
