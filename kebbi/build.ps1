# Builds medcare-kebbi.apk with the Android SDK's own tools: no Gradle, nothing downloaded, nothing written on C:.
# -Device names the robot (device/<name>.json: kebbi-air or kebbi-3); the APK carries that profile as device.json.
param([Parameter(Mandatory)][ValidateScript({ Test-Path "$PSScriptRoot\device\$_.json" })][string]$Device)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$sdk = "$env:LOCALAPPDATA\Android\Sdk"
$tools = "$sdk\build-tools\36.0.0"
$platform = "$sdk\platforms\android-34\android.jar"
$jdk = "$env:ProgramFiles\Android\Android Studio\jbr\bin"
$nuwa = "$PSScriptRoot\nuwa-sdk\aar"   # NUWA's SDK 2.1.0.08, copied from C:\medcareai\kebbi-research (PROVENANCE.md)
# The SDK's http jars are left out: Android has those classes, and the neck and motions never use them.
$jars = @("$nuwa\classes.jar") + (Get-ChildItem "$nuwa\libs\*.jar" -Exclude http*).FullName
$out = "$root\build"
$env:TEMP = $env:TMP = "$root\tmp"

function Invoke-Tool([string] $exe, [string[]] $arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$([IO.Path]::GetFileName($exe)) failed ($LASTEXITCODE)" }
}

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force "$out\classes", $env:TEMP | Out-Null

Invoke-Tool "$tools\aapt2.exe" @('compile', '--dir', "$root\android\res", '-o', "$out\res.zip")
# Her face and her movements: the same files as the preview page's; and the robot's body
New-Item -ItemType Directory -Force "$out\assets" | Out-Null
Copy-Item "$root\design\faces.json", "$root\design\emotions.json" "$out\assets"
Copy-Item "$root\device\$Device.json" "$out\assets\device.json"
Invoke-Tool "$tools\aapt2.exe" @('link', '-A', "$out\assets", '-I', $platform, '--manifest', "$root\android\AndroidManifest.xml",
    '-o', "$out\app.apk", "$out\res.zip")
Invoke-Tool "$jdk\javac.exe" (@('-J-Xmx256m', '-encoding', 'UTF-8', '-nowarn', '-Xlint:-options', '-source', '11', '-target', '11',
    '-classpath', (@($platform) + $jars -join ';'), '-d', "$out\classes") +
    (Get-ChildItem "$root\android\src" -Recurse -Filter *.java).FullName)
Invoke-Tool "$jdk\java.exe" (@('-Xmx512m', '-cp', "$tools\lib\d8.jar", 'com.android.tools.r8.D8', '--min-api', '28',
    '--lib', $platform, '--output', $out) + $jars + (Get-ChildItem "$out\classes" -Recurse -Filter *.class).FullName)

Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::Open("$out\app.apk", 'Update')
foreach ($dex in Get-ChildItem "$out\*.dex") {
    [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $dex.FullName, $dex.Name)
}
$zip.Dispose()

# One signing key for good: Android refuses an update signed with another.
$store = "$root\home\signing.keystore"
if (-not (Test-Path $store)) {
    Invoke-Tool "$jdk\keytool.exe" @('-genkeypair', '-keystore', $store, '-storepass', 'android', '-keypass', 'android',
        '-alias', 'kebbi', '-keyalg', 'RSA', '-keysize', '2048', '-validity', '10000', '-dname', 'CN=MedCare Kebbi')
}
Invoke-Tool "$tools\zipalign.exe" @('-f', '4', "$out\app.apk", "$out\aligned.apk")
Invoke-Tool "$jdk\java.exe" @('-jar', "$tools\lib\apksigner.jar", 'sign', '--ks', $store, '--ks-pass', 'pass:android',
    '--out', "$root\medcare-kebbi.apk", "$out\aligned.apk")
Remove-Item "$root\medcare-kebbi.apk.idsig" -ErrorAction SilentlyContinue
Get-Item "$root\medcare-kebbi.apk" | Select-Object FullName, Length, @{ Name = 'Device'; Expression = { $Device } }
