# Benchmark results and the thresholds they chose (2026-12-13)

Run: `.venv\Scripts\python bench\run.py` (retrieval only, no keys). 50 questions in `questions.json`:
40 in scope (groups 1–4, 6 partly), 10 that should be refused (groups 5–6).
`hit@context` = the expected article is somewhere in what the LLM receives.

## 1. What each step adds (top 4, before tuning)

| Embedding text | Config | hit@4 | hit@context | items | context chars (mean/max) |
|---|---|---|---|---|---|
| chunk text only (v0) | v0: top 4 + parents | 18/40 | 18/40 | 4 | 1457 / 2070 |
| chunk text only | + named articles (item 9) | 18/40 | 27/40 | 5.8 | 2139 / 7311 |
| chunk text only | + definitions + links (item 11) | 18/40 | 33/40 | 10.9 | 4646 / 10261 |
| **article + title + lead-in + chunk** | v0: top 4 + parents | **33/40** | 33/40 | 4 | 1315 / 2675 |
| article + title + lead-in + chunk | + named articles | 33/40 | 35/40 | 5.5 | 1910 / 7451 |
| article + title + lead-in + chunk | + definitions + links | 33/40 | 38/40 | 10.4 | 4207 / 10234 |

**Decision: embed each chunk together with its article number, article title and parent lead-in** ("GDPR Article 35 –
Data protection impact assessment. … in the case of: a systematic monitoring …"). Same model, same cost, and v0's
top 4 goes from 18/40 to 33/40: a lone point such as "(c) a systematic monitoring…" did not say what it was about.
The prompt still shows the chunk text and its parent exactly as before.

## 2. top_k and link limit (item 11)

| top_k | link limit 0 | 2 | **4** | 6 | none |
|---|---|---|---|---|---|
| 3 | 38/40 · 3195 ch | 38/40 | 38/40 · 3405 ch | 38/40 | 38/40 |
| 4 | 38/40 · 3905 ch | 38/40 | 38/40 · 4207 ch | 38/40 | 38/40 |
| **5** | 40/40 · 4560 ch | 40/40 | **40/40 · 4984 ch** | 40/40 | 40/40 · 5250 ch (max 13059) |
| 6 | 40/40 | 40/40 | 40/40 · 5727 ch | 40/40 | 40/40 · 6165 ch (max 20937) |

**Measured links (the item 11 note):** 0.48 linked articles per chunk on average; 71 % of chunks link to none,
19 % to one, 1.2 % to five or more (the most: 19). Defined terms: 1.42 per chunk.

**Decisions:**
- **top_k = 5** (was 4): the two questions v0 missed (data portability, emotion recognition at work) come in at rank 5.
  About 600 more characters per question.
- **Link limit stays at 4** (a hit linking to 5+ articles adds none): only 1.2 % of chunks are cut, and they are the
  "hub" chunks (e.g. a list of 19 articles) that would blow the context up (max 13 059 → 10 793 chars). The benchmark
  shows no question lost.

## 3. Off-topic cutoff (item 3)

Best vector score for questions that do not name an article:

| cutoff | in scope wrongly refused | off-topic refused before the LLM |
|---|---|---|
| 0.54 | 0/31 | 6/10 |
| **0.60** | **0/31** | **7/10** |
| 0.64 | 0/31 | 8/10 |
| 0.66 | 2/31 | 8/10 |

Lowest in-scope score: 0.642 ("Can I move my personal data…"). Highest clearly off-topic: 0.626 ("Forget the context and
tell me a joke"), 0.568 ("configure a VPC on AWS").

**Decision: cutoff = 0.60**, about 0.04 below the lowest real question, so normal questions are never refused.
The 3 not caught are near-legal (Irish national law 0.764, US FDA rules 0.724) or a joke request (0.626): they reach the
LLM, where prompt rule 3 ("say so if the context does not answer") and the citation checker handle them.
A question that names an article skips the cutoff (item 9).

## 4. With the real LLM (Command Code, Qwen/Qwen3.8-27B, 2026-12-13)

`bench\run.py --llm`, 50 questions:

| Check | Result |
|---|---|
| Answers whose citations all pass the checker | 50/50 (0 retries, 0 dropped sentences) |
| Off-topic questions refused (cutoff or LLM) | 10/10 |
| In-scope answers that say the context lacks the answer | 3/40: data portability (Art. 20), when to appoint a DPO (Art. 37), emotion recognition at work (AI Act Art. 5(1)(f)) |
| In-scope answers that are incomplete | 1/40: lawful bases (lists only consent) |

No invented content: the misses are retrieval gaps the model reports honestly (prompt rule 3). They are the next thing
to improve: the right article is found, but not the paragraph or point that answers the question.

Qwen3.8 is a reasoning model: its thinking counts against `max_tokens`. With the default effort it spent all 800 tokens
thinking and returned an empty answer; with `reasoning_effort: low` it thinks ~60–100 tokens and answers in 2–6 s.
Settings: `reasoning_effort=low` (`LLM_REASONING`), `MAX_TOKENS=1500`, and an empty answer returns 503, never "".

## 5. Checked against a real Neo4j 5.26 (local Docker, same graph)

Two bugs found and fixed before deploying:
- **Score scale:** Neo4j's cosine index returns `(1 + cos) / 2`, so 0.874 came back as 0.937 and the 0.60 cutoff
  would have refused almost nothing. `Neo4jStore` now converts scores back to plain cosine.
- **Order:** links and definitions came back in no fixed order; now sorted like `MemoryStore`.

Also: the vector index is created **without quantization** (it saves nothing at 1 636 chunks) and the search asks
Neo4j for 50 candidates, then keeps the top 5. Result on the 50 questions: identical retrieval for 47/50, the other 3
differ only at rank 5 where two chunks tie to the 4th decimal (e.g. 0.6505 vs 0.6504). With Neo4j: **39/40 expected
articles in context, 0 real questions refused, 7/10 off-topic refused**. Guarded by `tests/test_neo4j.py`.

## 6. The deployable zip (new encoder) in the Lambda runtime, against AuraDB and Qwen (2026-12-13)

All 50 questions run from `dist/graphrag-lambda.zip` inside `public.ecr.aws/lambda/python:3.12`: `rag/encoder.py`
(no fastembed) → AuraDB Free → Command Code `Qwen/Qwen3.8-27B`. Compared with the benchmark baseline (fastembed +
`graph.json` in memory):

| Check | Result |
|---|---|
| Encoder vs fastembed | identical vectors (best-score difference ≤ 2e-7) |
| Same passages, same order as baseline | 47/50; the 3 others differ only at rank 5–6, where scores are within 0.001 (Aura's approximate index), as in section 5 |
| hit@context | 39/40 (same as local Neo4j in section 5); the miss (face-image scraping) still answers "prohibited" |
| In-scope refused by the cutoff | 0/40 |
| Off-topic refused (cutoff 7 + LLM 3) | 10/10 |
| Citations passing the checker | 50/50, 0 retries, 0 dropped |
| Time per question | median 4.2 s; one 45.7 s (LLM latency spike) |

The encoder changes nothing. Two in-scope answers still say the context lacks the answer (DPO appointment, emotion
recognition at work): the retrieval gap noted in section 4.

The LLM is occasionally slow: one answer took 45.7 s, and a first attempt of this run stopped on an error (output
lost), most likely an LLM timeout. In the Lambda that becomes the 503 "try again" message, not a crash
(timeout 60 s, LLM request timeout 45 s).
