<#
Starts everything Kebbi needs on this laptop: her program (start-kebbi.cmd) and the MedCare server.
The scheduled task "MedCare Kebbi startup" runs it at sign-in, also after a Windows Update restart (14 Dec 2026).
What already runs is left alone. Reachy is never touched.

    .\start-at-signin.ps1              # start what is not running
    .\start-at-signin.ps1 -Install     # register the sign-in task
    .\start-at-signin.ps1 -Uninstall   # remove it

Log: home\.medcare_kebbi\signin.log; the server's part: C:\medcareai\MedAiCarePlus\logs\startup-<date>.log
#>
param([switch]$Install, [switch]$Uninstall)
$task = 'MedCare Kebbi startup'
$server = 'C:\medcareai\MedAiCarePlus'
$log = Join-Path $PSScriptRoot 'home\.medcare_kebbi\signin.log'

if ($Uninstall) { Unregister-ScheduledTask -TaskName $task -Confirm:$false; exit }
if ($Install) {
    $user = "$env:USERDOMAIN\$env:USERNAME"
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument (
        '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}"' -f $PSCommandPath)
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
    Register-ScheduledTask -TaskName $task -Action $action -Settings $settings -Force `
        -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $user) `
        -Principal (New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive) `
        -Description "Starts Kebbi's program and the MedCare server at sign-in"
    exit
}

function Write-Log([string]$Text) {
    Add-Content -LiteralPath $log -Encoding UTF8 -Value ('{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Text)
}
function Test-Kebbi { [bool](Get-NetTCPConnection -State Listen -LocalPort 8765 -ErrorAction SilentlyContinue) }

# Her program first: it waits for the server by itself, and Kebbi then says which part is missing.
if (Test-Kebbi) {
    Write-Log "Kebbi's program: already running"
} else {
    Start-Process -FilePath (Join-Path $PSScriptRoot 'start-kebbi.cmd') -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
    $until = (Get-Date).AddSeconds(90)
    while (-not (Test-Kebbi) -and (Get-Date) -lt $until) { Start-Sleep -Seconds 2 }
    Write-Log ("Kebbi's program: " + $(if (Test-Kebbi) { 'started' } else { 'FAILED: port 8765 is not open after 90 s' }))
}

# -Reconcile: the LINE webhook is registered again only when its tunnel changed.
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$server\scripts\medcare-boot.ps1" -RepoRoot $server -Reconcile -NoRobot | Out-Null
$code = $LASTEXITCODE
Write-Log ('MedCare server: ' + $(if ($code -eq 0) { 'ready' } else { "FAILED (exit $code), see $server\logs" }))
exit $code
