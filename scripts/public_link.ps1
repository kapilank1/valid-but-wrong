<#
Expose the live demo (API + mission console) on public HTTPS links through Cloudflare quick tunnels.

    powershell -ExecutionPolicy Bypass -File scripts\public_link.ps1          # start; prints the console link
    powershell -ExecutionPolicy Bypass -File scripts\public_link.ps1 -Stop    # stop everything this script started

It runs a separate copy of the stack on ports 8010 (API) and 3010 (console), so dev servers on 8000/3000 (console)
and 3001 (apps/site) keep working. Quick-tunnel URLs are random and change on every start, so the console is rebuilt (into .next-public) with
the new API URL each time, and the API only accepts browser calls from the new console URL (CORS).
Needs cloudflared (winget install --id Cloudflare.cloudflared). The laptop must stay awake and online.
Credentials stay local: the API reads .env (Tiger Data), the console reads apps/console/.env.local (Cartesia).
#>
param([switch]$Stop, [int]$ApiPort = 8010, [int]$ConsolePort = 3010)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $env:TEMP "vbw-public"
$Cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
if (-not (Test-Path $Cloudflared)) { $Cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source }

function Stop-Ours {
    # Match on the ports this script uses, never on the developer's 8000/3000 servers. Command lines are compared with
    # quotes removed (node/pnpm quote every argument: "next" "start" "-p" "3001"), and whatever still listens on our
    # ports is stopped too, so a stale copy can never keep serving an old build.
    $patterns = @("localhost:$ApiPort", "localhost:$ConsolePort", "serve.py --port $ApiPort", "start -p $ConsolePort")
    $pids = @(Get-CimInstance Win32_Process | Where-Object {
        $cl = ("" + $_.CommandLine) -replace '"', ''
        $cl -and ($patterns | Where-Object { $cl -like "*$_*" })
    } | ForEach-Object { $_.ProcessId })
    $pids += @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in @($ApiPort, $ConsolePort) } | ForEach-Object { $_.OwningProcess })
    foreach ($id in ($pids | Sort-Object -Unique)) {
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($p) { Write-Host "stopping pid ${id}: $($p.ProcessName)"; Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    }
    Start-Sleep -Seconds 1
}

function Wait-Url([string]$log) {
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline) {
        $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($m) { return $m.Matches[0].Value }
        Start-Sleep -Seconds 2
    }
    throw "no tunnel URL in $log after 90 s (is the network blocking Cloudflare?)"
}

function Wait-Http([string]$url, [int]$seconds = 120) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try { if ((Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 $url).StatusCode -eq 200) { return } } catch {}
        Start-Sleep -Seconds 2
    }
    throw "$url did not answer within $seconds s"
}

if ($Stop) { Stop-Ours; return }
if (-not $Cloudflared) { throw "cloudflared not found: winget install --id Cloudflare.cloudflared" }

Stop-Ours
New-Item -ItemType Directory -Force $LogDir | Out-Null

Write-Host "starting tunnels..."
$apiLog = Join-Path $LogDir "tunnel_api.log"; $consoleLog = Join-Path $LogDir "tunnel_console.log"
Remove-Item $apiLog, $consoleLog -ErrorAction SilentlyContinue
Start-Process -FilePath $Cloudflared -ArgumentList "tunnel --no-autoupdate --url http://localhost:$ApiPort" `
    -RedirectStandardError $apiLog -RedirectStandardOutput "$apiLog.out" -WindowStyle Hidden
Start-Process -FilePath $Cloudflared -ArgumentList "tunnel --no-autoupdate --url http://localhost:$ConsolePort" `
    -RedirectStandardError $consoleLog -RedirectStandardOutput "$consoleLog.out" -WindowStyle Hidden
$ApiUrl = Wait-Url $apiLog
$ConsoleUrl = Wait-Url $consoleLog

Write-Host "starting API on :$ApiPort (CORS: $ConsoleUrl)..."
$env:VBW_CORS_ORIGINS = $ConsoleUrl
Start-Process -FilePath "uv" -ArgumentList "run python scripts/serve.py --port $ApiPort" -WorkingDirectory $Root `
    -RedirectStandardOutput (Join-Path $LogDir "api.out") -RedirectStandardError (Join-Path $LogDir "api.log") `
    -WindowStyle Hidden

Write-Host "building console for $ApiUrl..."
$env:NEXT_PUBLIC_VBW_API = $ApiUrl
$env:NEXT_DIST_DIR = ".next-public"
& pnpm --dir (Join-Path $Root "apps\console") build | Out-File -Encoding utf8 (Join-Path $LogDir "console_build.log")
if ($LASTEXITCODE -ne 0) { throw "console build failed; see $LogDir\console_build.log" }
# Start-Process can't launch pnpm (a .ps1/.cmd shim) with redirected output, so run Next's CLI with node directly.
$node = (Get-Command node -ErrorAction Stop).Source
Start-Process -FilePath $node -ArgumentList "node_modules\next\dist\bin\next start -p $ConsolePort" `
    -WorkingDirectory (Join-Path $Root "apps\console") -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir "console.out") -RedirectStandardError (Join-Path $LogDir "console.log")

Wait-Http "http://127.0.0.1:$ApiPort/api/health"
Wait-Http "http://127.0.0.1:$ConsolePort/"

Set-Content -Encoding ascii (Join-Path $LogDir "urls.txt") "console $ConsoleUrl`napi $ApiUrl"
Write-Host ""
Write-Host "PUBLIC DEMO LINK:  $ConsoleUrl" -ForegroundColor Green
Write-Host "(API: $ApiUrl  - logs in $LogDir; stop with -Stop)"
# A fresh trycloudflare.com name can take a minute or two to resolve everywhere; that's not a failure.
try { Wait-Http "$ConsoleUrl/" 180; Write-Host "public link answers." -ForegroundColor Green }
catch { Write-Host "public link not reachable yet from this machine; try it in a browser in a minute." -ForegroundColor Yellow }
