<#
Deploys (or updates) the whole AWS side in one go. Run it yourself from the graphrag-app folder:

    .\infra\deploy.ps1 -AllowedOrigin https://yourname.github.io -BudgetEmail you@example.com

Needs: AWS CLI logged in (aws sts get-caller-identity works). Builds the zip with lambda\package.py (no Docker, no ECR).
Secrets are read from graphrag-app\.env (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, and LLM_API_KEY or
COMMAND_CODE_API_KEY) and stored as SecureString in Parameter Store on every run, so the two stay in sync.
A secret that is in neither .env nor Parameter Store is asked for (typed hidden).
Run it again after any code change: it builds a new image and updates the function.
#>
param(
    [Parameter(Mandatory = $true)][string]$AllowedOrigin,
    [Parameter(Mandatory = $true)][string]$BudgetEmail,
    [string]$Region = 'eu-west-3',
    [string]$Prefix = '/graphrag/',
    [string]$Stack = 'graphrag-assistant',
    [string]$Bucket = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

function Invoke-Checked([scriptblock]$cmd) { & $cmd; if ($LASTEXITCODE -ne 0) { throw "failed: $cmd" } }

$account = (aws sts get-caller-identity --query Account --output text)
if ($LASTEXITCODE -ne 0) { throw 'AWS CLI is not logged in (run aws configure or aws sso login).' }
Write-Host "Account $account, region $Region"

# 1. Secrets (item 1): from .env when there, otherwise asked for if Parameter Store does not have them yet
$envFile = @{}
if (Test-Path "$root\.env") {
    foreach ($line in Get-Content "$root\.env") {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') { $envFile[$Matches[1]] = $Matches[2].Trim('"').Trim("'") }
    }
    if (-not $envFile['LLM_API_KEY'] -and $envFile['COMMAND_CODE_API_KEY']) { $envFile['LLM_API_KEY'] = $envFile['COMMAND_CODE_API_KEY'] }
}
foreach ($name in 'NEO4J_URI', 'NEO4J_USERNAME', 'NEO4J_PASSWORD', 'LLM_API_KEY') {
    $plain = $envFile[$name]
    if (-not $plain) {
        aws ssm get-parameter --region $Region --name "$Prefix$name" --query Parameter.Name --output text 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { continue }
        $secure = Read-Host "Value for $name" -AsSecureString
        $plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
    }
    if ($plain) {
        $tmp = New-TemporaryFile
        @{ Name = "$Prefix$name"; Value = $plain; Type = 'SecureString'; Overwrite = $true } | ConvertTo-Json | Set-Content -Encoding ascii $tmp
        Invoke-Checked { aws ssm put-parameter --region $Region --cli-input-json "file://$tmp" | Out-Null }
        Remove-Item $tmp
        Write-Host "stored $Prefix$name"
    }
}

# 2. Code: build the zip, upload it to a private S3 bucket (only the latest zip is kept)
if (-not $Bucket) { $Bucket = "graphrag-code-$account-$Region" }
aws s3api head-bucket --bucket $Bucket 2>$null
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked { aws s3api create-bucket --bucket $Bucket --region $Region --create-bucket-configuration LocationConstraint=$Region | Out-Null }
    Invoke-Checked { aws s3api put-public-access-block --bucket $Bucket --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true }
}
Invoke-Checked { & "$root\.venv\Scripts\python.exe" "$root\lambda\package.py" }
$key = 'graphrag-lambda-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.zip'
Invoke-Checked { aws s3 cp "$root\dist\graphrag-lambda.zip" "s3://$Bucket/$key" --region $Region }

# 3. Everything else (items 2, 3, 4, 17, 18): one CloudFormation stack in Paris
Invoke-Checked { aws cloudformation deploy --region $Region --stack-name $Stack --template-file "$root\infra\template.yaml" `
    --capabilities CAPABILITY_IAM --parameter-overrides "CodeBucket=$Bucket" "CodeKey=$key" "AllowedOrigin=$AllowedOrigin" "BudgetEmail=$BudgetEmail" "ParamPrefix=$Prefix" }
$url = aws cloudformation describe-stacks --region $Region --stack-name $Stack --query "Stacks[0].Outputs[?OutputKey=='FunctionUrl'].OutputValue" --output text

# 4. Tell the page where the API is
"window.API_URL = '$url';" | Set-Content -Encoding utf8 "$root\web\config.js"
Write-Host "`nFunction URL: $url  (written to web\config.js)"
Write-Host "Smoke test:  .venv\Scripts\python tests\smoke_deployed.py $url"

# 5. Lambda keeps its own copy of the code: older zips in the bucket are not needed (S3 storage is the only cost)
aws s3 ls "s3://$Bucket/" --region $Region | ForEach-Object { ($_ -split '\s+')[-1] } |
    Where-Object { $_ -like 'graphrag-lambda-*.zip' -and $_ -ne $key } |
    ForEach-Object { aws s3 rm "s3://$Bucket/$_" --region $Region | Out-Null }
