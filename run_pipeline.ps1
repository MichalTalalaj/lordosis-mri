<#
Runs the tasks from TASKS.md one by one with Codex, unattended.

Usage (from the repo root, in PowerShell):
  .\run_pipeline.ps1 -StopAfter T00            # first try: just T00, then check the result
  .\run_pipeline.ps1 -From T01 -StopAfter T03  # stop after the ground truth, to look at the QC sheet
  .\run_pipeline.ps1 -From T05                 # the rest, to the end

It stops by itself when:
  - Codex reports NEEDS_USER or a FAILed check
  - Codex leaves uncommitted changes or no status file
  - a training run fails
  - Codex keeps failing (e.g. usage limit) after the retries
Logs: runs\codex\ (Codex final messages) and runs\logs\ (training runs).
#>
param(
    [string]$From = "T00",
    [string]$StopAfter = "T15",
    [string]$Model = "gpt-6.3-astra",
    [int]$RetryWaitMinutes = 60,   # wait after a Codex error (e.g. 5-hour limit), then retry
    [int]$MaxRetries = 6
)

$ErrorActionPreference = "Stop"
$AllTasks   = @("T00","T01","T02","T03","T05","T06","T07","T08","T09","T10","T11","T12","T13","T14","T15")  # T04 is the optional human check
$HighEffort = @("T03","T15")
$StatusFile = "runs\codex_status.json"
New-Item -ItemType Directory -Force "runs\codex", "runs\logs" | Out-Null

function Stop-Pipeline([string]$reason) {
    Write-Host "`n=== PIPELINE STOPPED: $reason ===" -ForegroundColor Red
    exit 1
}

function Invoke-Codex([string]$task, [string]$prompt) {
    $effort = if ($HighEffort -contains $task) { "high" } else { "medium" }
    for ($attempt = 0; $attempt -le $MaxRetries; $attempt++) {
        if (Test-Path $StatusFile) { Remove-Item $StatusFile }
        $log = "runs\codex\{0}_{1}.md" -f $task, (Get-Date -Format "yyyyMMdd_HHmmss")
        Write-Host "`n--- Codex: $task (effort $effort, attempt $($attempt + 1)) ---" -ForegroundColor Cyan
        codex exec -m $Model -c "model_reasoning_effort=$effort" -c "sandbox_workspace_write.network_access=true" --sandbox workspace-write -o $log $prompt
        if ($LASTEXITCODE -eq 0) { break }
        if ($attempt -eq $MaxRetries) { Stop-Pipeline "Codex failed $($MaxRetries + 1) times on $task. See $log" }
        Write-Host "Codex error (often the usage limit). Waiting $RetryWaitMinutes min..." -ForegroundColor Yellow
        Start-Sleep -Seconds ($RetryWaitMinutes * 60)
        $prompt = "A previous session on $task was interrupted. Check git status and the repo state, then continue $task following AGENTS.md."
    }
    if (-not (Test-Path $StatusFile)) { Stop-Pipeline "$task finished without $StatusFile. See $log" }
    $s = Get-Content $StatusFile -Raw | ConvertFrom-Json
    Write-Host "Status: $($s.status) | verification: $($s.verification) | $($s.message)"
    if ($s.status -ne "NEEDS_USER") { Save-Work $task $s.message }
    return $s
}

# Codex can't write to .git inside its sandbox, so the script commits its work.
function Save-Work([string]$task, [string]$msg) {
    uv run ruff format . *> $null      # formatting/safe lint fixes only; never blocks
    uv run ruff check --fix . *> $null
    git add -A
    $staged = @(git diff --cached --name-only)
    if ($staged.Count -eq 0) { return }
    $bad = $staged | Where-Object { $_ -match '^(data|cache|runs)/' -or $_ -match '\.(nii|gz|dcm|npy|pt|pth|ckpt|db)$' }
    if ($bad) { git reset -q; Stop-Pipeline "Refusing to commit data/caches/checkpoints: $($bad -join ', ')" }
    $clean = $msg -replace '[^\w\s\.,:;()\-/%+]', ''
    if ($clean.Length -gt 100) { $clean = $clean.Substring(0, 100) }
    git commit -q -m "${task}: $clean"
    if ($LASTEXITCODE -ne 0) { Stop-Pipeline "git commit failed for $task" }
    Write-Host "Committed: ${task}: $clean" -ForegroundColor DarkGray
}

function Invoke-Run([string]$task, $s) {
    if ($s.module -notmatch '^[a-z_]+$') { Stop-Pipeline "Suspicious module name '$($s.module)'" }
    $runArgs = @($s.args)
    foreach ($a in $runArgs) {
        if ($a -notmatch '^[A-Za-z0-9_\-\./:=,]+$') { Stop-Pipeline "Suspicious argument '$a'" }
    }
    $log = "runs\logs\{0}_{1}_{2}.log" -f $task, $s.module, (Get-Date -Format "yyyyMMdd_HHmmss")
    Write-Host "`n--- Run: uv run python -m lordosis.$($s.module) $($runArgs -join ' ')  (~$($s.eta_minutes) min) ---" -ForegroundColor Cyan
    & uv run python -m "lordosis.$($s.module)" @runArgs 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { Stop-Pipeline "Run for $task failed. Log: $log" }
    return $log
}

$started = $false
foreach ($task in $AllTasks) {
    if ($task -eq $From) { $started = $true }
    if (-not $started) { continue }

    $s = Invoke-Codex $task "Read AGENTS.md and TASKS.md. Do $task only, following the safety rails. If earlier work on $task is already in the working tree, continue from it. Fix lint, failing tests and bugs in your own code yourself without asking; stop with NEEDS_USER only for decisions outside the task. Finish with the session-end steps from AGENTS.md."
    $runs = 0
    while ($s.status -eq "RUN_REQUIRED") {
        if (++$runs -gt 5) { Stop-Pipeline "$task asked for more than 5 runs" }
        $log = Invoke-Run $task $s
        $s = Invoke-Codex $task "The full run for $task finished (module $($s.module), log: $log). Read AGENTS.md, check the outputs, then continue $task. Finish with the session-end steps from AGENTS.md."
    }
    if ($s.status -ne "DONE" -or $s.verification -ne "PASS") {
        Stop-Pipeline "$task -> $($s.status) / $($s.verification): $($s.message)"
    }
    Write-Host "=== $task DONE ===" -ForegroundColor Green
    if ($task -eq $StopAfter) { Write-Host "`nStopped after $task as requested." -ForegroundColor Green; exit 0 }
}
Write-Host "`nAll tasks finished." -ForegroundColor Green
