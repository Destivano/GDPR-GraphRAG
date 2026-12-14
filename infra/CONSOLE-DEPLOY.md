# Deploy by hand in the AWS console

This builds the same thing as `deploy.ps1` and `template.yaml`, one click at a time.
Region for everything: **Europe (Paris) eu-west-3** (top-right corner of the console).

The Lambda is a **zip** (no ECR, no container image): code + Linux libraries + the embedding model, 100 MB zipped,
188 MB unzipped (Lambda's limit is 250 MB). It is over the console's 50 MB direct-upload limit, so it goes through
an S3 bucket. Build it first, on your PC:

```powershell
.venv\Scripts\python lambda\package.py --verify
```

This writes `dist\graphrag-lambda.zip`. `--verify` (needs Docker Desktop, about a minute) runs the zip inside the real
Lambda Python 3.12 image and checks it embeds questions exactly like the graph was built. Without Docker, leave
`--verify` out.

---

## 1. Secrets: Systems Manager → Parameter Store

Create 4 parameters. For each one: **Create parameter** → Tier *Standard* → Type **SecureString** (KMS key: the default
`alias/aws/ssm`) → value copied from `graphrag-app\.env`.

| Name | Value from .env |
|---|---|
| `/graphrag/NEO4J_URI` | NEO4J_URI |
| `/graphrag/NEO4J_USERNAME` | NEO4J_USERNAME |
| `/graphrag/NEO4J_PASSWORD` | NEO4J_PASSWORD |
| `/graphrag/LLM_API_KEY` | COMMAND_CODE_API_KEY |

## 2. Code: S3

1. **S3 → Create bucket**. Name e.g. `graphrag-code-<something unique>` (names are global). Region **eu-west-3**.
   Leave **Block all public access** on. Create.
2. Open the bucket → **Upload** → `dist\graphrag-lambda.zip` → Upload. Copy its **S3 URI**
   (`s3://graphrag-code-.../graphrag-lambda.zip`) from the object page.

Cost: ~100 MB in S3 ≈ 0.003 $ a month. Lambda keeps its own copy of the code, so you may delete the zip from the
bucket once step 6 is done.

## 3. Rate-limit table: DynamoDB

1. **Create table**, name `graphrag-rate`, partition key `pk` (String). Table settings: *Customize* → capacity mode
   **On-demand**. Create.
2. Open the table → **Additional settings** → **Time to Live** → turn on, attribute name `expires_at`.

## 4. Log group: CloudWatch

**Log groups → Create log group**, name `/aws/lambda/graphrag-assistant`, retention **30 days**.
(Create it before the function: otherwise Lambda makes one that keeps logs forever.)

## 5. Role: IAM

1. **Roles → Create role** → trusted entity *AWS service*, use case **Lambda**. Skip the permissions page. Name
   `graphrag-lambda-role`. Create.
2. Open the role → **Add permissions → Create inline policy** → JSON. Paste the policy below, replacing
   `ACCOUNT_ID` (12 digits, top-right menu) in the three places. Name it `graphrag-least-privilege`.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": "ssm:GetParameters",
      "Resource": "arn:aws:ssm:eu-west-3:ACCOUNT_ID:parameter/graphrag/*" },
    { "Effect": "Allow", "Action": "dynamodb:UpdateItem",
      "Resource": "arn:aws:dynamodb:eu-west-3:ACCOUNT_ID:table/graphrag-rate" },
    { "Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "arn:aws:logs:eu-west-3:ACCOUNT_ID:log-group:/aws/lambda/graphrag-assistant:*" }
  ]
}
```

## 6. Function: Lambda

1. **Create function → Author from scratch**. Name `graphrag-assistant`. Runtime **Python 3.12**. Architecture
   **x86_64**. Under *Change default execution role* → **Use an existing role** → `graphrag-lambda-role`. Create.
2. **Code** tab → **Upload from → Amazon S3 location** → paste the S3 URI from step 2 → Save.
3. **Runtime settings → Edit**: handler `app.handler` (the default `lambda_function.lambda_handler` would fail). Save.
4. **Configuration → General configuration → Edit**: memory **1024 MB**, timeout **1 min**. Save.
5. **Configuration → Environment variables → Edit**, add:

| Key | Value |
|---|---|
| `PARAM_PREFIX` | `/graphrag/` |
| `RATE_TABLE` | `graphrag-rate` |
| `LLM_BASE_URL` | `https://api.commandcode.ai/provider/v1` |
| `LLM_MODEL` | `Qwen/Qwen3.8-27B` |
| `LLM_FALLBACK_MODEL` | `Qwen/Qwen3.8-Flash` (optional: this is the default; answers when `LLM_MODEL` fails) |

6. **Configuration → Function URL → Create function URL**: auth type **NONE**. Expand *Additional settings* →
   **Configure CORS**: allow origin `https://<your-github-name>.github.io`, allow methods `GET` and `POST`,
   allow headers `content-type`, max age `3600`. Save, and copy the **Function URL**.
7. Check **Configuration → Permissions → Resource-based policy statements**: there must be a statement allowing
   `lambda:InvokeFunctionUrl` for everyone (the console adds it). If the URL later answers `403 Forbidden`, also add
   one: **Add permissions → Function URL** → auth type NONE, and one for `lambda:InvokeFunction` with principal `*`.

**Quick test:** open the Function URL in your browser. You should see JSON with `versions` (the first call takes
~10 s: cold start).

## 7. Budget: Billing → Budgets

**Create budget → Use a template → Zero spend budget** would email about the fraction of a cent the S3 zip costs, so pick
**Customize → Cost budget**, monthly, amount **1 USD**. Alerts: *Actual* > 100 % and *Forecasted* > 100 %, your
email. Confirm the email AWS sends.

## 8. Web page: GitHub Pages

1. Put the Function URL into `web/config.js`:
   `window.API_URL = 'https://xxxxxxxx.lambda-url.eu-west-3.on.aws/';`
2. Publish the `web/` folder with GitHub Pages (repository → Settings → Pages).
3. Check everything from your PC:

```powershell
.venv\Scripts\python tests\smoke_deployed.py https://xxxxxxxx.lambda-url.eu-west-3.on.aws/
```

## Updating later

Code change: `lambda\package.py`, upload the new zip to the bucket, then **Lambda → Code → Upload from → Amazon S3
location** with its URI. A new graph: run `ingest\load_neo4j.py` again (nothing to change in AWS).
