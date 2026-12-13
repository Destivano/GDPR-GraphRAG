# EU AI law assistant (GraphRAG): GDPR + EU AI Act

Ask a question on a GitHub Pages site; a Lambda in Paris finds the right articles in a Neo4j graph and an LLM answers
with a citation after every sentence. Built from `../graphrag-design-lab/` (design steps 01–06, checklist items 1–18).

```
ingest/parse_eurlex.py    law XHTML -> Regulation / Article / Paragraph / Chunk            (item 5)
ingest/references.py      "Article 6(1)", "Articles 15 to 22" -> REFERS_TO links            (item 6)
ingest/definitions.py     terms of GDPR Art. 4 / AI Act Art. 3 -> USES_TERM links           (item 7)
ingest/build_graph.py     download (Cellar API) + parse + links + embed -> data/graph.json
ingest/load_neo4j.py      data/graph.json -> AuraDB (+ vector index); safe to re-run       (item 8)
rag/pipeline.py           cutoff, named articles, one hop, each node once, prompt, citation checker
rag/store.py              Neo4jStore (Lambda) and MemoryStore (tests, benchmark, local run)
lambda/app.py             handler: Parameter Store keys, per-IP limit, length cap, logs
lambda/package.py         builds dist/graphrag-lambda.zip (code + Linux libraries + model), --verify in the Lambda runtime
rag/encoder.py            question embedding without fastembed (identical vectors, fits the 250 MB zip limit)
infra/template.yaml       CloudFormation: Lambda, function URL + CORS, DynamoDB, IAM role, logs, budget
infra/deploy.ps1          one command: secrets -> zip to S3 -> stack -> web/config.js
web/index.html            the page (banner with text versions, clickable citations, notices)
bench/                    50 questions + benchmark; RESULTS.md explains every threshold
tests/                    unit tests, quality tests, local server, deployed smoke test
```

## Chosen settings (from `bench/RESULTS.md`)

| Setting | Value | Why |
|---|---|---|
| Embedding text | article + title + parent lead-in + chunk | hit@4 18/40 → 33/40 |
| top_k | 5 | 40/40 expected articles in context (39/40 on Neo4j: one float tie at rank 5) |
| Off-topic cutoff | 0.60 | 0 real questions refused, 7/10 off-topic refused without an LLM call |
| Link limit | ≤ 4 linked articles per hit | links average 0.48 per chunk; cuts only the 1.2 % hub chunks |
| Named-article cap | 6000 characters | about 1500 tokens |
| Question length | 500 characters | |
| Rate limit | 3 questions / minute / IP | |
| max_tokens | 800 | |

## Run it on your computer (no accounts needed)

```powershell
.venv\Scripts\python -m pytest -q tests
```

```powershell
.venv\Scripts\python tests\local_server.py
```

Then open http://localhost:9000. Without `LLM_API_KEY` a stand-in LLM answers (it quotes the retrieved labels); set
`$env:LLM_API_KEY="..."` first to use the real LLM.

```powershell
.venv\Scripts\python bench\run.py
```

## Deploy (about 20 minutes, everything on free tiers)

You need: an AWS account (console, or the AWS CLI logged in for deploy.ps1) and a GitHub account. Docker is only
used by `lambda\package.py --verify`.

**1. Neo4j AuraDB Free.** Create a free instance at console.neo4j.io (pick an EU region if offered) and download the
credentials file. Load the graph:

```powershell
$env:NEO4J_URI="neo4j+s://xxxxxxxx.databases.neo4j.io"; $env:NEO4J_USERNAME="neo4j"; $env:NEO4J_PASSWORD="your-password"
```

```powershell
.venv\Scripts\python ingest\load_neo4j.py
```

Expected: `Article 218, Chunk 1636, Paragraph 928, Regulation 2` and links `PART_OF 2782, REFERS_TO 790, USES_TERM 2323`.

If it fails with `Unable to retrieve routing information` / `CERTIFICATE_VERIFY_FAILED` on Windows, the Windows certificate
store does not know Aura's certificate chain; use Python's bundle instead (the Lambda image is not affected):

```powershell
$env:SSL_CERT_FILE = (.venv\Scripts\python -c "import certifi; print(certifi.where())")
```

**2. LLM key.** Command Code (Studio → API keys; needs a paid plan). Default: `https://api.commandcode.ai/provider/v1`,
model `Qwen/Qwen3.8-27B` (template parameters `LlmBaseUrl` / `LlmModel`; any OpenAI-compatible API works).

**3. AWS (Paris).** To do it by hand in the console instead, follow `infra/CONSOLE-DEPLOY.md`. Your GitHub Pages origin is `https://<your-github-name>.github.io`.

```powershell
.\infra\deploy.ps1 -AllowedOrigin https://yourname.github.io -BudgetEmail you@example.com
```

It copies the secrets from `.env` (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, COMMAND_CODE_API_KEY) into SecureString
parameters under `/graphrag/` on every run; any that are missing are asked for (hidden input).
Confirm the AWS Budgets email when it arrives. Then:

```powershell
.venv\Scripts\python tests\smoke_deployed.py https://xxxx.lambda-url.eu-west-3.on.aws/
```

The CORS rule blocks browsers on other sites, not this script, so it works from your computer.

**4. GitHub Pages.** Put `web/index.html` and `web/config.js` (written by the deploy script) in a repository, then
Settings → Pages → deploy from the branch.

**5. LLM benchmark** (optional, ~55 LLM calls):

```powershell
$env:LLM_API_KEY="your-command-code-key"; .venv\Scripts\python bench\run.py --llm
```

## Updating a law text (item 8)

Change the CELEX number / version date in `ingest/build_graph.py` `SOURCES`, delete the old file in `data/raw/`, then
run `build_graph.py` and `load_neo4j.py` again. The banner reads the new date from the graph.

## Costs

AuraDB Free, Lambda / DynamoDB / CloudWatch / Parameter Store (Standard): 0. No ECR: the code is a zip, and the one
zip kept in S3 (~100 MB) costs about 0.003 $ per month (0 if you delete it: Lambda keeps its own copy). Budget alert at 1 $. LLM: Command Code plan (billed by Command Code, not AWS).

## Known limits

- Recitals and annexes are not in the graph (Annex III high-risk list is referenced but not searchable).
- AuraDB Free pauses after 3 days without queries: resume it in the console (the page then shows an error until resumed).
- The LLM provider is outside the EU (notice on the page).
- The per-IP limit does not stop someone with many IP addresses; the budget alert and Command Code's own limits are the backstop.
