<#
Runs the tasks from TASKS.md one by one with Codex, unattended.
Run it in a normal PowerShell window (Windows Terminal), NOT inside VS Code:
VS Code can restart or inject commands into its terminals.
 
Usage (from the repo root):
  .\run_pipeline.ps1 -From T00 -StopAfter T03
  .\run_pipeline.ps1 -From T05 -Push          # -Push: git push after every commit
 
It stops by itself when:
  - Codex reports NEEDS_USER or a FAILed check
  - Codex writes no status file
  - a training run fails
  - Codex keeps failing (e.g. usage limit) after the retries
  - anything unexpected throws an error (shown in red)
Logs: runs\logs\pipeline_*.log (everything this window shows),
      runs\codex\ (Codex final messages), runs\logs\T*_*.log (training runs).
#>
param(
    [string]$From = "T00",
    [string]$StopAfter = "T15",
    [string]$Model = "gpt-6.3-astra",
    [int]$RetryWaitMinutes = 60,   # wait after a Codex error (e.g. 5-hour limit), then retry
    [int]$MaxRetries = 6,
    [switch]$Push
)
 
$ErrorActionPreference = "Continue"   # native tools (git, uv, codex) are checked via exit codes
$AllTasks   = @("T00","T01","T02","T03","T05","T06","T07","T08","T09","T10","T11","T12","T13","T14","T15","T16")  # T04 is the optional human check
$HighEffort = @("T03","T15")
$StatusFile = "runs\codex_status.json"
New-Item -ItemType Directory -Force "runs\codex", "runs\logs" | Out-Null
Start-Transcript -Path ("runs\logs\pipeline_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss")) | Out-Null
 
function Stop-Pipeline([string]$reason) {
    Write-Host "`n=== PIPELINE STOPPED: $reason ===" -ForegroundColor Red
    Stop-Transcript | Out-Null
    exit 1
}
 
# Codex can't write to .git inside its sandbox, so the script commits its work.
function Save-Work([string]$task, [string]$msg) {
    uv run ruff format . 2>&1 | Out-Null      # formatting/safe lint fixes only; never blocks
    uv run ruff check --fix . 2>&1 | Out-Null
    git add -A 2>&1 | Out-Null
    $staged = @(git diff --cached --name-only)
    if ($staged.Count -eq 0) { Write-Host "Nothing to commit for $task." -ForegroundColor DarkGray; return }
    $bad = $staged | Where-Object { $_ -match '^(data|cache|runs)/' -or $_ -match '\.(nii|gz|dcm|npy|pt|pth|ckpt|db)$' }
    if ($bad) { git reset -q; Stop-Pipeline "Refusing to commit data/caches/checkpoints: $($bad -join ', ')" }
    $clean = $msg -replace '[^\w\s\.,:;()\-/%+]', ''
    if ($clean.Length -gt 100) { $clean = $clean.Substring(0, 100) }
    git commit -q -m "${task}: $clean" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { Stop-Pipeline "git commit failed for $task" }
    Write-Host "Committed: ${task}: $clean" -ForegroundColor DarkGray
    if ($Push) {
        git push -q 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Host "WARNING: git push failed (commit is safe locally; push later by hand)." -ForegroundColor Yellow }
        else { Write-Host "Pushed." -ForegroundColor DarkGray }
    }
}
 
function Invoke-Codex([string]$task, [string]$prompt) {
    $effort = if ($HighEffort -contains $task) { "high" } else { "medium" }
    for ($attempt = 0; $attempt -le $MaxRetries; $attempt++) {
        if (Test-Path $StatusFile) { Remove-Item $StatusFile }
        $log = "runs\codex\{0}_{1}.md" -f $task, (Get-Date -Format "yyyyMMdd_HHmmss")
        Write-Host "`n--- Codex: $task (effort $effort, attempt $($attempt + 1)) ---" -ForegroundColor Cyan
        # Out-Host: show Codex output on screen without it leaking into this function's return value
        codex exec -m $Model -c "model_reasoning_effort=$effort" -c "sandbox_workspace_write.network_access=true" --sandbox workspace-write -o $log $prompt | Out-Host
        $code = $LASTEXITCODE
        Write-Host "Codex exit code: $code" -ForegroundColor DarkGray
        if ($code -eq 0) { break }
        if ($attempt -eq $MaxRetries) { Stop-Pipeline "Codex failed $($MaxRetries + 1) times on $task. See $log" }
        Write-Host "Codex error (often the usage limit). Waiting $RetryWaitMinutes min..." -ForegroundColor Yellow
        Start-Sleep -Seconds ($RetryWaitMinutes * 60)
        $prompt = "A previous session on $task was interrupted. Check git status and the repo state, then continue $task following AGENTS.md."
    }
    if (-not (Test-Path $StatusFile)) { Stop-Pipeline "$task finished without $StatusFile. See $log" }
    $s = Get-Content $StatusFile -Raw | ConvertFrom-Json
    Write-Host "Status: $($s.status) | verification: $($s.verification) | $($s.message)" -ForegroundColor White
    if ($s.status -ne "NEEDS_USER") { Save-Work $task $s.message }
    return $s
}
 
function Invoke-Run([string]$task, $s) {
    if ($s.module -notmatch '^[a-z_]+$') { Stop-Pipeline "Suspicious module name '$($s.module)'" }
    $runArgs = @($s.args)
    foreach ($a in $runArgs) {
        if ($a -notmatch '^[A-Za-z0-9_\-\./:=,]+$') { Stop-Pipeline "Suspicious argument '$a'" }
    }
    $log = "runs\logs\{0}_{1}_{2}.log" -f $task, $s.module, (Get-Date -Format "yyyyMMdd_HHmmss")
    Write-Host "`n--- Run: uv run python -m lordosis.$($s.module) $($runArgs -join ' ')  (~$($s.eta_minutes) min) ---" -ForegroundColor Cyan
    & uv run python -m "lordosis.$($s.module)" @runArgs 2>&1 | Tee-Object -FilePath $log | Out-Host
    if ($LASTEXITCODE -ne 0) { Stop-Pipeline "Run for $task failed. Log: $log" }
    return $log
}
 
try {
    if (git status --porcelain) {
        Write-Host "Note: uncommitted changes present; they will be included in the next task's commit." -ForegroundColor Yellow
    }
    $started = $false
    foreach ($task in $AllTasks) {
        if ($task -eq $From) { $started = $true }
        if (-not $started) { continue }
 
        $s = Invoke-Codex $task "Read AGENTS.md and TASKS.md. Do $task only, following the safety rails. If earlier work on $task is already in the repo or working tree, verify and continue from it. Fix lint, failing tests and bugs in your own code yourself without asking; stop with NEEDS_USER only for decisions outside the task. Finish with the session-end steps from AGENTS.md."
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
        if ($task -eq $StopAfter) {
            Write-Host "`nStopped after $task as requested." -ForegroundColor Green
            Stop-Transcript | Out-Null
            exit 0
        }
    }
    Write-Host "`nAll tasks finished." -ForegroundColor Green
    Stop-Transcript | Out-Null
}
catch {
    Stop-Pipeline "Script error: $($_.Exception.Message) (line $($_.InvocationInfo.ScriptLineNumber))"
}