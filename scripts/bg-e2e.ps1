# Build with cargo build -p opal-desktop --example bg_probe. Run on an idle desktop.
# Full run: .\scripts\bg-e2e.ps1 -NotepadHwnd 12345 -CheckEsc -CheckStop
# Supply a disposable, empty, non-minimized background Notepad window. Its text will
# change. Use an Esc-safe foreground window. Stop cancels ALL tasks and closes tabs.
# Exit 0 = pass, 1 = failure, 2 = not wired, 3 = incomplete coverage.
param(
    [long]$NotepadHwnd,
    [switch]$CheckEsc,
    [switch]$CheckStop,
    [string]$Probe = "$PSScriptRoot\..\target\debug\examples\bg_probe.exe"
)
$ErrorActionPreference = 'Stop'
$rows = [Collections.Generic.List[object]]::new()
function Add-Result($test, $result, $detail) {
    $rows.Add([pscustomobject]@{Test=$test; Result=$result; Detail=$detail})
}
function Assert-Test($condition, $message) {
    if (!$condition) { throw $message }
}

function Start-Request($method, $body) {
    $pipe = [IO.Pipes.NamedPipeClientStream]::new('.', 'opal-ipc', 'InOut', 'Asynchronous')
    try {
        $pipe.Connect(3000)
        $request = @{method=$method}
        if ($body) { $request.params = $body }
        $bytes = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json $request -Compress -Depth 15) + "`n")
        $pipe.Write($bytes, 0, $bytes.Length)
        $reader = [IO.StreamReader]::new($pipe)
        return @{Reader=$reader; Task=$reader.ReadLineAsync()}
    } catch { $pipe.Dispose(); throw }
}
function Receive-Reply($pending) {
    try {
        Assert-Test ($pending.Task.Wait(30000)) 'IPC timeout'
        $line = $pending.Task.Result
        Assert-Test ($null -ne $line) 'Daemon closed pipe without reply'
        $reply = ConvertFrom-Json -InputObject $line
        if ($reply.type -eq 'error' -and $reply.data -match 'background mode not wired yet|unknown variant .bg_open.') {
            throw 'not wired'
        }
        return $reply
    } finally { $pending.Reader.Dispose() }
}
function Invoke-Request($method, $body, $expected) {
    $reply = Receive-Reply (Start-Request $method $body)
    if ($reply.type -eq 'error') { throw $reply.data }
    Assert-Test ($reply.type -eq $expected) "$method returned $($reply.type), expected $expected"
    return $reply.data
}
function Get-Observation($target) {
    Invoke-Request bg_observe @{target=$target} observation
}
function New-Batch($target, $seq, $actions) {
    @{target=$target; batch=@{observation_seq=$seq; actions=@($actions); observe_after=$false}}
}
function Test-Edit($target, $obs, $field, $marker) {
    Assert-Test ($null -ne $field.id) 'Missing edit control'
    $actions = @(
        @{type='click';target=@{element=$field.id}}
        @{type='type_text';text=$marker}
        @{type='read_page'}
    )
    $report = Invoke-Request bg_act_batch (New-Batch $target $obs.seq $actions) report
    Assert-Test ($report.status -eq 'completed' -and $report.executed -eq 3) "$($report.status) $($report.error)"
    Assert-Test ($report.read_output -match $marker) 'Batch read_page did not return typed marker'
    $page = Invoke-Request bg_read_page @{target=$target} text
    Assert-Test ($page -match $marker) 'bg_read_page did not return typed marker'
}
function Test-Cancel($target, $esc) {
    $obs = Get-Observation $target
    $pending = Start-Request bg_act_batch (New-Batch $target $obs.seq @(
        @{type='wait_ms';ms=4000}
        @{type='read_page'}
    ))
    try {
        Start-Sleep -Milliseconds 400
        Assert-Test (!$pending.Task.IsCompleted) 'Wait batch finished too early'
        if ($esc) {
            Write-Host 'Press Esc now (within 3 seconds)'
            $watch = [Diagnostics.Stopwatch]::StartNew()
            while ($watch.ElapsedMilliseconds -lt 3000 -and !([OpalProbeWin]::GetAsyncKeyState(27) -band 32768)) {
                Start-Sleep -Milliseconds 10
            }
            Assert-Test ($watch.ElapsedMilliseconds -lt 3000) 'Esc not observed'
            $expected = 'completed'
        } else {
            $null = Invoke-Request stop $null ok
            $expected = 'interrupted'
        }
        $reply = Receive-Reply $pending
        # A stop answers like the foreground does: error "interrupted" (or an interrupted report).
        $ok = ($reply.type -eq 'report' -and $reply.data.status -eq $expected) -or ($expected -eq 'interrupted' -and $reply.type -eq 'error' -and $reply.data -eq 'interrupted')
        Assert-Test $ok "Expected $expected, got $($reply.type) $($reply.data.status)$($reply.data)"
    } finally { $pending.Reader.Dispose() }
}

if (!('OpalProbeWin' -as [type])) {
    Add-Type @"
using System;
using System.Runtime.InteropServices;
public class OpalProbeWin {
    [DllImport("user32.dll")] public static extern short GetAsyncKeyState(int key);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
    [DllImport("user32.dll")] public static extern uint GetDpiForSystem();
}
"@
}
$proc = [Diagnostics.Process]::new()
$proc.StartInfo.FileName = (Resolve-Path $Probe).Path
$proc.StartInfo.Arguments = '--duration 180 --json --until-stdin'
$proc.StartInfo.UseShellExecute = $false
$proc.StartInfo.CreateNoWindow = $true
$proc.StartInfo.RedirectStandardInput = $true
$proc.StartInfo.RedirectStandardOutput = $true
$proc.StartInfo.RedirectStandardError = $true
$null = $proc.Start()
$test = 'probe startup'
try {
    Assert-Test ($proc.StandardError.ReadLine() -eq 'ready') 'Probe failed to start'
    $events = $proc.StandardError.ReadToEndAsync()
    # Windows shows the probe's own "app starting" cursor until its message loop runs; let it settle.
    Start-Sleep -Milliseconds 500
    $test = 'BgOpen'
    $html = '<title>Opal test</title><input placeholder=Name oninput="document.querySelector(''p'').textContent=this.value"><p>Ready</p>'
    $target = Invoke-Request bg_open @{url=('data:text/html,' + [uri]::EscapeDataString($html));show=$false} target
    Assert-Test ($target.tab.Length -gt 0) 'Missing tab'
    Add-Result $test PASS $target.tab
    $test = 'Browser click/type/read'
    $obs = Get-Observation $target
    $field = $obs.elements | Where-Object control_type -eq Edit | Select-Object -First 1
    Test-Edit $target $obs $field 'OpalBrowser42'
    Add-Result $test PASS 'marker verified'

    $test = 'Stale observation'
    $fresh = Get-Observation $target
    Assert-Test ($fresh.seq -ne $obs.seq) 'Observation sequence did not advance'
    $report = Invoke-Request bg_act_batch (New-Batch $target $obs.seq @{type='read_page'}) report
    Assert-Test ($report.status -eq 'failed' -and $report.error -match 'stale observation') 'Expected stale observation failure'
    Add-Result $test PASS $report.error

    $test = 'Notepad SetValue'
    if ($NotepadHwnd) {
        $native = @{hwnd=$NotepadHwnd}
        $obs = Get-Observation $native
        Assert-Test ($obs.window.hwnd -eq $NotepadHwnd) 'Wrong window'
        Assert-Test ([OpalProbeWin]::GetForegroundWindow().ToInt64() -ne $NotepadHwnd) 'Notepad is foreground'
        $fields = @($obs.elements | Where-Object { $_.control_type -in 'Document','Edit' -and $_.enabled })
        # Any disposable native window works (Notepad, Character Map); type_text appends, so the marker check holds either way.
        $fields = @($fields | Sort-Object { [bool]$_.value })
        Assert-Test ($fields.Count -ge 1) 'Expected an editor'
        Test-Edit $native $obs $fields[0] 'OpalNative42'
        Add-Result $test PASS 'marker verified'
    } else { Add-Result $test SKIP 'Supply -NotepadHwnd' }

    $test = 'Esc'
    if ($CheckEsc) { Test-Cancel $target $true; Add-Result $test PASS 'completed' }
    else { Add-Result $test SKIP 'Supply -CheckEsc' }

    $test = 'Banking'
    $reply = Receive-Reply (Start-Request bg_open @{url='https://sparkasse.invalid/login';show=$false})
    Assert-Test ($reply.type -in 'blocked','error' -and $reply.data -match 'banking') 'Expected banking refusal'
    Add-Result $test PASS 'refused'

    $test = 'Stop'
    if ($CheckStop) { Test-Cancel $target $false; Add-Result $test PASS 'interrupted' }
    else { Add-Result $test SKIP 'Supply -CheckStop' }

    $test = 'System DPI 150%'
    $old = [OpalProbeWin]::SetThreadDpiAwarenessContext([IntPtr](-4))
    try { $dpi = [OpalProbeWin]::GetDpiForSystem() }
    finally { $null = [OpalProbeWin]::SetThreadDpiAwarenessContext($old) }
    if ($dpi -eq 144) { Add-Result $test PASS '144 DPI' }
    else { Add-Result $test SKIP "$dpi DPI, rerun at 150%" }
} catch {
    if ($_.Exception.Message -eq 'not wired') { Add-Result $test SKIP 'not wired' }
    else { Add-Result $test FAIL $_.Exception.Message }
} finally {
    try {
        Start-Sleep -Milliseconds 150
        Assert-Test (!$proc.HasExited) 'Probe stopped before test completion'
        $proc.StandardInput.WriteLine('stop')
        Assert-Test ($proc.WaitForExit(5000)) 'Probe shutdown timeout'
        $summary = ConvertFrom-Json -InputObject $proc.StandardOutput.ReadToEnd()
        if ($events.Result) { Write-Host $events.Result }
        Assert-Test ($proc.ExitCode -eq 0 -and $summary.violations -eq 0) "$($summary.violations) violations"
        Add-Result Probe PASS "0 violations in $($summary.duration_ms) ms"
    } catch { Add-Result Probe FAIL $_.Exception.Message }
    finally { $proc.Dispose() }
}
$rows | Format-Table -AutoSize -Wrap
if ($rows.Result -contains 'FAIL') { exit 1 }
if ($rows.Detail -contains 'not wired') { exit 2 }
if ($rows.Result -contains 'SKIP') { exit 3 }
exit 0

