<#
Reads what the port needs to know from a Kebbi 3 on the USB cable and writes device\kebbi-3.measured.json.

READ ONLY. Every command it sends to the robot is in $READS below: getprop, wm size and density (asked, never set),
dumpsys, pm list and query, settings get, ime list, /proc. It installs nothing, starts or stops nothing, changes no
setting and moves no motor. It writes nothing secret: no serial number, no network address, no account.

    .\tools\probe-kebbi3.ps1               # the one robot on the cable
    .\tools\probe-kebbi3.ps1 -Serial <id>  # one of several (the serial is used, not written down)

Then compare device\kebbi-3.measured.json with device\kebbi-3.json and fill in what it answers (PORT.md, step 4).
#>
param([string]$Serial, [string]$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe")

$PROBE_VERSION = 1
# Everything the robot is asked. Nothing else is sent to it: Read-Robot refuses a name that is not here.
$READS = [ordered]@{
    props            = 'getprop'
    wm_size          = 'wm size'
    wm_density       = 'wm density'
    display          = "dumpsys display | grep -E 'DisplayDeviceInfo|mBaseDisplayInfo' | head -n 6"
    insets           = "dumpsys window | grep -E 'InsetsSource|mStableInsets|navigationBars|statusBars' | head -n 40"
    features         = 'pm list features'
    camera           = 'dumpsys media.camera'
    audio_policy     = 'dumpsys media.audio_policy'
    packages         = 'pm list packages'
    third_party      = 'pm list packages -3'
    boot_receivers   = 'cmd package query-receivers --brief -a android.intent.action.BOOT_COMPLETED'
    resumed          = "dumpsys activity activities | grep -E 'ResumedActivity|mFocusedApp' | head -n 6"
    services         = "dumpsys activity services | grep -E 'ServiceRecord[{]' | head -n 200"
    webview          = 'dumpsys webviewupdate'
    keyboards        = 'ime list -s'
    keyboard_default = 'settings get secure default_input_method'
    sensor_privacy   = 'dumpsys sensor_privacy'
    battery          = 'dumpsys battery'
    memory           = 'head -n 3 /proc/meminfo'
    tcp              = 'cat /proc/net/tcp /proc/net/tcp6'
    package          = "dumpsys package {0} | grep -E 'versionName=|versionCode=|targetSdk=' | head -n 3"   # {0}: a NUWA package
}
# (Single quotes inside: Windows PowerShell 5.1 drops double quotes from a native command's argument.)
# getprop keys worth keeping; nothing with a serial number (PowerShell names ignore case: not $props)
$KEEP = 'ro.product.model', 'ro.product.manufacturer', 'ro.product.brand', 'ro.product.name', 'ro.product.device',
    'ro.build.version.release', 'ro.build.version.sdk', 'ro.build.version.security_patch', 'ro.build.display.id',
    'ro.build.type', 'ro.debuggable', 'ro.secure', 'ro.build.version.min_supported_target_sdk', 'ro.product.cpu.abilist',
    'ro.board.platform', 'ro.hardware', 'ro.soc.manufacturer', 'ro.soc.model', 'ro.sf.lcd_density',
    'ro.product.first_api_level', 'persist.sys.locale', 'persist.sys.timezone'

function Read-Lines([string]$Text) { if ($Text) { @($Text -split "`r?`n") } else { @() } }

<# dumpsys media.camera: each camera's static metadata, the values the port needs (Eye.java, host/robot.py). #>
function Read-CameraDump([string]$Text) {
    $cameras = @()
    $sections = [regex]::Split($Text, '(?m)^(?===\s*Camera HAL device )')
    foreach ($section in $sections) {
        $head = [regex]::Match($section, '^==\s*Camera HAL device (\S+)')
        if (-not $head.Success) { continue }
        $tags = @{}
        $tag = $null
        foreach ($line in (Read-Lines $section)) {
            $m = [regex]::Match($line, '^\s+(android\.[A-Za-z0-9_.]+) \([0-9a-fA-F]+\): \w+\[\d+\]')
            if ($m.Success) { $tag = $m.Groups[1].Value; $tags[$tag] = @(); continue }
            $v = [regex]::Match($line, '^\s+\[(.*)\]\s*$')
            if ($v.Success -and $tag) { $tags[$tag] += @($v.Groups[1].Value.Trim() -split '\s+' | Where-Object { $_ }) }
            elseif ($line -match '^\S|^\s{0,4}\S') { $tag = $null }
        }
        $all = { param($name) if ($tags.ContainsKey($name)) { $tags[$name] } else { @() } }
        $first = { param($name) @(& $all $name) | Select-Object -First 1 }
        $facing = switch (& $first 'android.lens.facing') { { $_ -in '0', 'FRONT' } { 'front' } { $_ -in '1', 'BACK' } { 'back' }
            { $_ -in '2', 'EXTERNAL' } { 'external' } default { $_ } }
        $yuv = @()
        $streams = @(& $all 'android.scaler.availableStreamConfigurations')
        for ($i = 0; $i + 3 -lt $streams.Count; $i += 4) {
            $format, $w, $h, $way = $streams[$i..($i + 3)]
            if ($format -in '35', '0x23', 'YUV_420_888', 'YCbCr_420_888' -and $way -in '0', 'OUTPUT') { $yuv += "${w}x$h" }
        }
        $fps = @()
        $ranges = @(& $all 'android.control.aeAvailableTargetFpsRanges')
        for ($i = 0; $i + 1 -lt $ranges.Count; $i += 2) { $fps += "$($ranges[$i])-$($ranges[$i + 1])" }
        $afNames = @{ '0' = 'OFF'; '1' = 'AUTO'; '2' = 'MACRO'; '3' = 'CONTINUOUS_VIDEO'; '4' = 'CONTINUOUS_PICTURE'; '5' = 'EDOF' }
        $af = @(& $all 'android.control.afAvailableModes' | ForEach-Object { if ($afNames.ContainsKey($_)) { $afNames[$_] } else { $_ } })
        $focal = @(& $all 'android.lens.info.availableFocalLengths' | ForEach-Object { [double]$_ })
        $sensor = @(& $all 'android.sensor.info.physicalSize' | ForEach-Object { [double]$_ })
        $view = $null
        if ($focal.Count -and $sensor.Count -eq 2 -and $focal[0] -gt 0) {
            $view = [math]::Round(2 * [math]::Atan($sensor[0] / (2 * $focal[0])) * 180 / [math]::PI, 1)
        }
        $cameras += [ordered]@{
            id                          = ($head.Groups[1].Value -split '/')[-1]
            hal_device                  = $head.Groups[1].Value
            facing                      = $facing
            sensor_orientation          = & $first 'android.sensor.orientation'
            hardware_level              = & $first 'android.info.supportedHardwareLevel'
            yuv_output_sizes            = $yuv
            offers_640x480_yuv          = $yuv -contains '640x480'
            ae_fps_ranges               = $fps
            af_modes                    = $af
            minimum_focus_distance      = & $first 'android.lens.info.minimumFocusDistance'
            focal_lengths_mm            = $focal
            sensor_size_mm              = $sensor
            pixel_array                 = @(& $all 'android.sensor.info.pixelArraySize')
            hfov_deg_from_optics        = $view
        }
    }
    , $cameras
}

<# /proc/net/tcp*: the ports something listens on (only the numbers: no address is kept); null if it was not readable. #>
function Read-ListeningPorts([string]$Text) {
    if ($Text -notmatch 'local_address') { return $null }
    $ports = foreach ($line in (Read-Lines $Text)) {
        $f = @($line.Trim() -split '\s+')
        if ($f.Count -gt 3 -and $f[3] -eq '0A' -and $f[1] -match ':([0-9A-F]{4})$') { [Convert]::ToInt32($Matches[1], 16) }
    }
    , @($ports | Sort-Object -Unique)
}

if ($MyInvocation.InvocationName -eq '.') { return }   # dot-sourced: only the functions (checked without a robot)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root 'device\kebbi-3.measured.json'

$lines = @(& $adb devices -l | Select-Object -Skip 1 | Where-Object { $_ -match '\sdevice(\s|$)' })
if ($Serial) { $lines = @($lines | Where-Object { ($_ -split '\s+')[0] -eq $Serial }) }
if ($lines.Count -ne 1) {
    throw "Expected one robot on the USB cable (adb devices -l), found $($lines.Count). -Serial picks one; 'unauthorized': accept the USB debugging question on the robot."
}
$serialNow = ($lines[0] -split '\s+')[0]
$adbLine = (@($lines[0] -split '\s+') | Select-Object -Skip 1) -join ' '   # without the serial

function Read-Robot([string]$Name, [string]$Package) {
    if (-not $READS.Contains($Name)) { throw "not a read: $Name" }
    $command = $READS[$Name]
    if (-not $Package -and $command -match '\{0\}') { throw "a package read needs its package: $Name" }
    if ($Package) {
        if ($Package -notmatch '^[A-Za-z0-9_.]+$' -or $command -notmatch '\{0\}') { throw "not a package read: $Name $Package" }
        $command = $command -f $Package
    }
    $text = (& $adb -s $serialNow shell $command) -join "`n"
    Write-Host ("  {0,-17} {1,7} characters" -f "$Name $Package".Trim(), $text.Length)
    $text
}

Write-Host "Reading the robot on the cable ($adbLine); nothing on it is changed."
$raw = [ordered]@{}
foreach ($name in @($READS.Keys | Where-Object { $_ -ne 'package' })) { $raw[$name] = Read-Robot $name }

$props = [ordered]@{}
foreach ($line in (Read-Lines $raw.props)) {
    if ($line -match '^\[([^\]]+)\]: \[(.*)\]$' -and $KEEP -contains $Matches[1]) { $props[$Matches[1]] = $Matches[2] }
}
$nuwa = @()
foreach ($line in (Read-Lines $raw.packages)) {
    if ($line -match '^package:([A-Za-z0-9_.]+)$') {
        $name = $Matches[1]   # before the next -match replaces $Matches
        if ($name -notmatch 'nuwa') { continue }
        $nuwa += [ordered]@{ package = $name; version = ((Read-Robot 'package' $name) -replace '\s+', ' ').Trim() }
    }
}
$packages = @(Read-Lines $raw.packages | ForEach-Object { $_ -replace '^package:', '' })
$ports = Read-ListeningPorts $raw.tcp
$cameras = Read-CameraDump $raw.camera
$model = $props['ro.product.model']
# The Kebbi 3's model name has one owner: its profile
$kebbi3 = Get-Content (Join-Path $PSScriptRoot '..\device\kebbi-3.json') -Raw -Encoding UTF8 | ConvertFrom-Json
# Hardware addresses (Bluetooth, Wi-Fi) can stand in the audio and camera reports: never written
$hide = { param($text) if ($text) { [regex]::Replace($text, '(?i)\b([0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b', 'xx:xx:xx:xx:xx:xx') } else { $text } }

$result = [ordered]@{
    probe            = "tools/probe-kebbi3.ps1 v$PROBE_VERSION"
    measured_at      = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz')
    adb_line         = $adbLine
    model            = $model
    is_kebbi_3       = $model -eq $kebbi3.model
    android_sdk      = $props['ro.build.version.sdk']
    props            = $props
    screen           = [ordered]@{ wm_size = $raw.wm_size; wm_density = $raw.wm_density; display = $raw.display; insets = $raw.insets }
    cameras          = $cameras
    camera_features  = @(Read-Lines $raw.features | Where-Object { $_ -match 'camera' })
    audio_features   = @(Read-Lines $raw.features | Where-Object { $_ -match 'microphone|audio' })
    audio_inputs     = @([regex]::Matches($raw.audio_policy, 'AUDIO_DEVICE_IN_[A-Z_0-9]+') | ForEach-Object { $_.Value } | Sort-Object -Unique)
    nuwa_packages    = $nuwa
    nuwa_robot_service = @($nuwa | Where-Object { $_.package -eq 'com.nuwarobotics.service' })
    third_party_apps = @(Read-Lines $raw.third_party | ForEach-Object { $_ -replace '^package:', '' })
    boot_receivers   = @(Read-Lines $raw.boot_receivers | Where-Object { $_ -and $_ -notmatch '^(android|com\.android)\.' })
    medcare_installed = $packages -contains 'tw.medcare.kebbi'
    resumed          = $raw.resumed
    nuwa_services_running = @(Read-Lines $raw.services | Where-Object { $_ -match 'nuwa' } | ForEach-Object { $_.Trim() })
    webview          = @(Read-Lines $raw.webview | Where-Object { $_ -match 'Current WebView package|version' } | Select-Object -First 4)
    keyboards        = @(Read-Lines $raw.keyboards)
    keyboard_default = $raw.keyboard_default
    sensor_privacy   = $raw.sensor_privacy
    battery          = @(Read-Lines $raw.battery | Where-Object { $_ -match 'level|status|powered|health|temperature|voltage' } | ForEach-Object { $_.Trim() })
    memory           = @(Read-Lines $raw.memory)
    listening_ports  = $ports
    port_8080_free   = if ($raw.tcp) { $ports -notcontains 8080 } else { $null }
    for_the_profile  = [ordered]@{
        'model'                    = $model
        'facts.android'            = "Android $($props['ro.build.version.release']), API $($props['ro.build.version.sdk'])"
        'facts.screen_density'     = $raw.wm_density
        'camera.id (the front one)' = @($cameras | Where-Object { $_.facing -eq 'front' } | ForEach-Object { $_.id })
        'camera: 640x480 YUV offered' = @($cameras | ForEach-Object { "$($_.id): $($_.offers_640x480_yuv)" })
        'camera.hfov_deg (estimate from the optics; host.neck_check measures it)' = @($cameras | ForEach-Object { "$($_.id): $($_.hfov_deg_from_optics)" })
        'camera.autofocus (CONTINUOUS_VIDEO offered)' = @($cameras | ForEach-Object { "$($_.id): $($_.af_modes -contains 'CONTINUOUS_VIDEO')" })
        'facts.camera_sensor_orientation' = @($cameras | ForEach-Object { "$($_.id): $($_.sensor_orientation)" })
        'facts.min_supported_target_sdk' = $props['ro.build.version.min_supported_target_sdk']
    }
    raw              = [ordered]@{ camera = (& $hide $raw.camera); audio_policy = (& $hide $raw.audio_policy); webview = $raw.webview }
}
if (-not $result.is_kebbi_3) { Write-Warning "This robot says it is '$model', not $($kebbi3.model) (Kebbi 3). The file is written anyway." }
$json = $result | ConvertTo-Json -Depth 8
[IO.File]::WriteAllText($out, $json, (New-Object Text.UTF8Encoding $false))
Write-Host "Written: $out ($($json.Length) characters). Cameras: $($cameras.Count); NUWA packages: $($nuwa.Count)."
