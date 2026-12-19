# Test log

Run on 2026-12-19 with `python tests/run_tests.py` (offline: the AI is replaced by a mock).

**Result: 31 of 31 tests passed.**

| ID | Test | Edge case | Result | What was checked |
|---|---|---|---|---|
| T01 | Sample CSV loads: 150 rows, no warnings |  | PASS | 150 rows, 0 warnings |
| T02 | Empty (0 byte) file shows a clear error | yes | PASS | The file is empty. Upload a CSV with a header row and at least one post. |
| T03 | Header-only CSV shows a clear error | yes | PASS | The file has the right columns but no rows. Add at least one post. |
| T04 | Wrong columns: error names every missing column |  | PASS | lists missing columns |
| T05 | Binary / non-CSV file gives a clear error | yes | PASS | Could not read this file as a CSV. Upload a comma-separated .csv file saved as U |
| T06 | Bad dates and non-numeric counts are dropped with a warning | yes | PASS | kept 1 of 5 rows, 5 warnings |
| T07 | Engagement score = likes + 2*comments + 3*shares |  | PASS | 10 + 8 + 6 = 24 |
| T08 | Best day and hour match an independent plain-Python calculation |  | PASS | both methods say Friday 19:00 |
| T09 | All-zero-engagement file: no top posts, no crash | yes | PASS | top_posts empty, best_time_slot still returns |
| T10 | Zero-engagement posts are never counted as top posts | yes | PASS | 4 zero-engagement posts excluded |
| T11 | Emoji-only captions: statistics work, no crash | yes | PASS | 3 emoji-only captions handled |
| T12 | Caption pattern counts are correct on a hand-made frame |  | PASS | hashtags, questions, emojis, words all correct |
| T13 | JSON parser accepts fences, wrapper keys, bare lists and prose |  | PASS | 4 valid shapes parsed, 3 bad inputs rejected |
| T14 | best_time checker understands equivalent formats and rejects wrong slots |  | PASS | 6 formats checked |
| T15 | Correct AI reply passes on the first attempt, best_time unchanged |  | PASS | 5 ideas, 1 call, no warnings: [] |
| T16 | Wrong best_time is caught, retried, then corrected to the pandas slot |  | PASS | retried once, corrected, user warned |
| T17 | Retry fixes a bad first reply (invalid JSON then valid) |  | PASS | recovered on attempt 2 |
| T18 | Invalid JSON twice raises a clear IdeaError |  | PASS | The AI did not return valid JSON, even after a retry. Please click Generate again. |
| T19 | Empty AI reply raises a clear IdeaError | yes | PASS | The AI did not return valid JSON, even after a retry. Please click Generate again. |
| T20 | Verbatim copy of an existing caption is dropped (Responsible AI) |  | PASS | 5th idea dropped, user warned |
| T21 | Misleading / engagement-bait / sensitive hashtags are removed (Responsible AI) |  | PASS | removed 3; #secure correctly kept |
| T22 | Unknown platform / post_type from the AI is rejected |  | PASS | TikTok rejected |
| T23 | Alternate key names from the AI (postType, bestTime) are understood |  | PASS | 5 ideas accepted first time |
| T24 | Groq errors become clear messages (auth, rate limit, retired model, network) |  | PASS | 4 error types mapped; retired-model message names the new model |
| T25 | Missing API key gives a clear message before any request |  | PASS | GROQ_API_KEY is missing. Add it to Streamlit Secrets or a .env file. |
| T26 | Prompt sends only needed data: 10 captions, no full CSV, no existing-caption list |  | PASS | user prompt is 3667 characters |
| T27 | Prompt v2 adds style targets that v1 does not have |  | PASS | only difference is the targets block + rule 7 |
| T28 | compare_prompts.py scoring works on a mock reply |  | PASS | good reply scores pass, wrong best_time scores fail |
| T29 | App end-to-end on the sample CSV: analysis + 5 idea cards, no errors |  | PASS | metrics correct, 5 caption cards rendered |
| T30 | App with no API key: clear message, Generate disabled, no crash | yes | PASS | error shown, button disabled |
| T31 | Secrets safety: no API key in tracked files, .env is git-ignored |  | PASS | no Groq key pattern found, .env absent |

## Live AI tests (real Groq model)

The offline tests above cannot judge the quality of the real model's writing. Run `python tests/compare_prompts.py` with a real `GROQ_API_KEY` to test the real model (see `prompt-comparison.md` and the README, section *Improvement and re-test*).
