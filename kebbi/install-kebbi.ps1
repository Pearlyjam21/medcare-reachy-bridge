# Puts the app on the Kebbi on the USB cable, with the key only this laptop and that Kebbi share. Run it again after a
# new build, or once Tailscale is on this laptop (the app then also finds the laptop without the cable).
# -Server <address>: Kebbi uses the server at this Tailscale address instead of this laptop (README: On another server).
# -Dashboard <https address>: the dashboard button opens MedCare there; -Dashboard laptop: the laptop's pages again. Left out: as it is.
param([string]$Server, [string]$Dashboard)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
$app = 'tw.medcare.kebbi'

# The robot the APK was built for (build.ps1 -Device): on another model it would move that body by the wrong limits.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead("$root\medcare-kebbi.apk")
try { $built = [IO.StreamReader]::new($zip.GetEntry('assets/device.json').Open()).ReadToEnd() | ConvertFrom-Json } finally { $zip.Dispose() }
$kebbi = @(& $adb devices -l | Select-String -Pattern '\sdevice\s' |
    ForEach-Object { ($_.Line -split '\s+')[0] })
if ($kebbi.Count -ne 1) { throw "Expected one Kebbi on the USB cable, found $($kebbi.Count)." }
$model = "$(& $adb -s $kebbi[0] shell getprop ro.product.model)".Trim()
if ($model -ne $built.model) {
    $why = "The robot on the cable is $model; this APK was built for $($built.model) ($($built.id)). Run build.ps1 -Device for it."
    # A model name nobody read from a robot yet only warns: it may simply be written differently
    if ($built.model_verified) { throw $why } else { Write-Warning "$why (model_verified is false in device\$($built.id).json: going on)" }
}
# Installing closes the app: never in the middle of a visit or a chat
try { $step = (Invoke-RestMethod -TimeoutSec 5 http://127.0.0.1:8043/api/status).slot_state } catch { $step = $null }
if ($step) { throw "Not installed: Kebbi is busy ($step). Run this again when the chat or the visit is over." }
& $adb -s $kebbi[0] install -r -g "$root\medcare-kebbi.apk"
if ($LASTEXITCODE -ne 0) { throw 'The app was not installed.' }

$userHome = $env:USERPROFILE
try {
    $env:USERPROFILE = "$root\home"
    Push-Location $root
    & "$root\venv\Scripts\python.exe" -X utf8 -m host --make-key
} finally { Pop-Location; $env:USERPROFILE = $userHome }

$address = if ($Server) { $Server } else { "$((Get-NetIPAddress -InterfaceAlias Tailscale -AddressFamily IPv4 -ErrorAction SilentlyContinue).IPAddress)" }
$files = @{ 'link.key' = (Get-Content "$root\home\.medcare_kebbi\link.key" -Raw); 'link.host' = $address }
if ($Dashboard) { $files['link.web'] = $Dashboard }
foreach ($name in $files.Keys) {   # through stdin: the key is never on a command line
    # cmd's "<", not PowerShell's pipe: that one adds bytes of its own
    $copy = "$root\home\$name.tmp"
    [IO.File]::WriteAllText($copy, $files[$name].Trim())
    cmd /c "`"$adb`" -s $($kebbi[0]) shell `"run-as $app sh -c 'umask 077; mkdir -p files; cat > files/$name'`" < `"$copy`""
    $failed = $LASTEXITCODE
    Remove-Item $copy
    if ($failed) { throw "$name was not written." }
}
& $adb -s $kebbi[0] shell "am force-stop $app && am start -n $app/.MainActivity" | Out-Null
Write-Host "Installed on Kebbi $($kebbi[0]). Tailscale address she uses: $(if ($address) { $address } else { 'none yet, USB cable only' })"
