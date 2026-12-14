# GDPR-GraphRAG

Ask questions about the **GDPR** and the **EU AI Act** in plain English and get answers built only from the official
law texts, with a citation after every sentence (e.g. `[GDPR Art. 33(1)]`). Click a citation to read the exact text
the answer came from.

**Try it:** https://destivano.github.io/GDPR-GraphRAG/

## Why a graph?

Plain vector search finds paragraphs that *sound* like the question, but laws depend on links: an article uses terms
defined elsewhere ("personal data", "provider") and points to other articles ("as referred to in Article 6(1)").
This app stores both regulations as a **knowledge graph** in Neo4j, so after the vector search it can follow those
links and give the LLM the definitions and referenced articles too.

## Architecture

[![Architecture: click to open the full-size image](docs/architecture.png)](docs/architecture.png)

Click the diagram to open it full size (7725 × 3690 px), or open the [vector version](docs/architecture.svg), which stays sharp at any zoom.

**Offline, run once:** download the consolidated texts from EUR-Lex → split into Regulation / Article / Paragraph /
Chunk nodes → find cross-references (`REFERS_TO`) and defined terms (`USES_TERM`) → embed each chunk → load into Neo4j.

**Online, per question:**

1. The page sends the question to an AWS Lambda function (Paris region).
2. The question is embedded and compared with every chunk (vector index). Off-topic questions are refused without
   calling the LLM.
3. Articles named in the question ("Article 35") are fetched directly; then one hop through the graph adds
   definitions and cross-referenced articles.
4. The LLM answers only from that context, citing each sentence; a checker rejects citations that are not in the
   context.

## Tools

| Part | Tool |
|---|---|
| Graph database | Neo4j AuraDB Free (vector index + Cypher) |
| Embeddings | `bge-small-en-v1.5` (ONNX, runs inside the Lambda: no embedding API) |
| LLM | Any OpenAI-compatible API; set up for Command Code: Qwen3.8-27B, with Qwen3.8-Flash as fallback if it fails |
| Back end | AWS Lambda (Python 3.12) with a function URL, DynamoDB (rate limit), SSM Parameter Store (secrets), CloudWatch |
| Front end | One static HTML page on GitHub Pages |
| Infrastructure | CloudFormation template or step-by-step console guide |
| Data | GDPR (2016/679) and AI Act (2024/1689) from EUR-Lex |

## Use it

### Online

Open https://destivano.github.io/GDPR-GraphRAG/ and ask, for example:

- *When must a personal data breach be notified?*
- *What does Article 35 GDPR require for a data protection impact assessment?*
- *Which AI practices are prohibited?*

Do not enter personal data: questions go to an LLM provider outside the EU. The answers are information about the law
texts, not legal advice.

### Locally (no cloud account needed)

Needs Python 3.12+.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\pip install fastembed neo4j numpy onnxruntime tokenizers beautifulsoup4 lxml pytest
```

Build the graph from the law texts (writes `data/graph.json`, a few minutes the first time):

```powershell
.venv\Scripts\python ingest\build_graph.py
```

Start the app at http://localhost:9000. It runs the real Lambda code against the local graph. Without an LLM key a
stand-in answers by quoting the retrieved articles; set `LLM_API_KEY` to use a real LLM:

```powershell
$env:LLM_API_KEY = "your-key"; .venv\Scripts\python tests\local_server.py
```

Tests and the 50-question benchmark:

```powershell
.venv\Scripts\python -m pytest -q tests
```

```powershell
.venv\Scripts\python bench\run.py
```

### Deploy your own

Everything runs on free tiers except the LLM key. Follow [infra/CONSOLE-DEPLOY.md](infra/CONSOLE-DEPLOY.md) to deploy
by hand in the AWS console, or run `infra\deploy.ps1` to deploy with CloudFormation. In short: load the graph into
AuraDB with `ingest\load_neo4j.py`, store the 4 secrets in Parameter Store, build the Lambda zip with
`lambda\package.py`, create the function from S3, then put its URL in `web/config.js`. Pushing to `main` publishes
the page.

## Repository

```
ingest/    download, parse, link and embed the law texts; load them into Neo4j
rag/       retrieval (vector search, named articles, one graph hop), prompt, citation checker, graph stores
lambda/    the Lambda handler and the zip builder
web/       the page
infra/     CloudFormation template, deploy script, console guide
bench/     50 test questions and how every threshold was chosen (RESULTS.md)
tests/     unit and quality tests, local server, smoke test for the deployed URL
docs/      architecture diagram
```

## Costs and limits

- About $0 a month on AWS (Lambda, DynamoDB, Parameter Store, CloudWatch on free tiers; the zip in S3 is ~$0.003), with
  a budget alert at $1. The LLM is billed by its provider.
- Recitals and annexes are not in the graph.
- AuraDB Free pauses after 3 days without queries; resume it in the Neo4j console.
- 3 questions per minute per IP address, 500 characters per question.
