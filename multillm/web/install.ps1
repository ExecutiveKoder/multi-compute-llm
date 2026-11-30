# Multi-Compute LLM one-paste installer for Windows.
#   & ([scriptblock]::Create((irm http://COORDINATOR:8700/install.ps1))) TOKEN
# Finds Python 3.10+ (or downloads a private copy, no admin needed), installs Multi-Compute LLM and the
# matching llama.cpp (CUDA on NVIDIA machines), opens the firewall, and starts it at every sign-in.
param([string]$Token)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest many times faster
$Coord = "__COORD__"
$PyRelease = "20261110"
$PyVersion = "3.12.16"

function Say($msg) { Write-Host "==> $msg" -ForegroundColor Green }
if (-not $Token) { throw "Missing cluster token. Copy the full command from the Multi-Compute LLM dashboard." }

$HomeDir = $env:USERPROFILE
$Dir = Join-Path $HomeDir "MultiLLM"
$PyDir = Join-Path $HomeDir ".multillm\python"

# ------------------------------------------------------------------ Python
function Test-Python($exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    if ($exe -like "*WindowsApps*") { return $false }   # the Microsoft Store stub, not a real Python
    try {
        & $exe -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

$Py = $null
$candidates = @("$PyDir\python.exe")
foreach ($v in "314", "313", "312", "311", "310") {
    $candidates += "$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe"
    $candidates += "$env:ProgramFiles\Python$v\python.exe"
}
foreach ($c in $candidates) { if (Test-Python $c) { $Py = $c; break } }
if (-not $Py -and (Get-Command py -ErrorAction SilentlyContinue)) {
    try { $p = (& py -3 -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1) } catch { $p = $null }
    if (Test-Python $p) { $Py = $p }
}
if (-not $Py) {
    Say "Python 3.10+ not found, downloading a private copy for Multi-Compute LLM (no admin needed)"
    $tgz = Join-Path $env:TEMP "multillm-python.tar.gz"
    Invoke-WebRequest "https://github.com/astral-sh/python-build-standalone/releases/download/$PyRelease/cpython-$PyVersion+$PyRelease-x86_64-pc-windows-msvc-install_only.tar.gz" -OutFile $tgz -UseBasicParsing
    if (Test-Path $PyDir) { Remove-Item -Recurse -Force $PyDir }
    New-Item -ItemType Directory -Force $PyDir | Out-Null
    tar -xzf $tgz -C $PyDir --strip-components=1
    if ($LASTEXITCODE -ne 0) { throw "Could not unpack Python." }
    Remove-Item $tgz
    $Py = "$PyDir\python.exe"
}
Say "Using Python: $Py"

# ------------------------------------------------------------------ Multi-Compute LLM
Say "Downloading Multi-Compute LLM from $Coord"
$zip = Join-Path $env:TEMP "multillm.zip"
Invoke-WebRequest "http://$Coord/multillm.zip" -OutFile $zip -UseBasicParsing
# Stop an older copy (if any) so its files can be replaced.
# Through cmd: Windows PowerShell 5 turns a native program's error text into a fatal error under
# ErrorActionPreference=Stop, and on a first install there is no task to end.
cmd /c 'schtasks /End /TN "MultiLLM agent" >nul 2>&1'
$global:LASTEXITCODE = 0
Get-Process ggml-rpc-server, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "multillm" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
& $Py -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $zip $HomeDir
Remove-Item $zip
Set-Location $Dir

Say "Installing llama.cpp"
& $Py -m multillm install
if ($LASTEXITCODE -ne 0) { throw "llama.cpp install failed (see above)." }

# ------------------------------------------------------------------ firewall
Say "Opening Multi-Compute LLM's ports in Windows Firewall"
# Windows pops up "allow this app?" the first time a program listens. A dismissed pop-up leaves a
# Block rule for that program (often pythonw.exe, which the background service uses), and Block
# rules beat any Allow rule. So: remove Block rules aimed at Multi-Compute LLM's programs, then allow each
# program by name plus the ports, on every network profile (home networks are often "Public").
$programs = @($Py, (Join-Path (Split-Path $Py) "pythonw.exe")) +
            @(Get-ChildItem -Recurse -Include ggml-rpc-server.exe, llama-server.exe "$HomeDir\.multillm\llama" -ErrorAction SilentlyContinue | ForEach-Object FullName)
$programList = ($programs | Where-Object { Test-Path $_ } | ForEach-Object { "'" + $_ + "'" }) -join ","
$fw = "Get-NetFirewallApplicationFilter | Where-Object { `$_.Program -match 'python|ggml-rpc-server|llama-server' } | Get-NetFirewallRule | Where-Object { `$_.Action -eq 'Block' -and `$_.Direction -eq 'Inbound' } | Remove-NetFirewallRule; " +
      "Get-NetFirewallRule -Direction Inbound -Action Block | Where-Object DisplayName -match 'python|ggml|llama' | Remove-NetFirewallRule; " +
      "Get-NetFirewallRule -DisplayName 'MultiLLM*' -ErrorAction SilentlyContinue | Remove-NetFirewallRule; " +
      "New-NetFirewallRule -DisplayName MultiLLM -Direction Inbound -Protocol TCP -LocalPort 48601,48602,48611,48612,50052,50062,8700 -Action Allow -Profile Any | Out-Null; " +
      "New-NetFirewallRule -DisplayName 'MultiLLM discovery' -Direction Inbound -Protocol UDP -LocalPort 48552 -Action Allow -Profile Any | Out-Null; " +
      "Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object { Set-NetAdapterPowerManagement -Name `$_.Name -AllowComputerToTurnOffDevice Disabled -ErrorAction SilentlyContinue }; " +
      "foreach (`$p in @($programList)) { New-NetFirewallRule -DisplayName ('MultiLLM ' + (Split-Path `$p -Leaf)) -Direction Inbound -Program `$p -Action Allow -Profile Any | Out-Null }"
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($admin) {
    Invoke-Expression $fw
} else {
    Write-Host "    Windows will ask for permission. Click Yes." -ForegroundColor Yellow
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($fw))
    try { Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList "-NoProfile", "-EncodedCommand", $encoded }
    catch { Write-Host "    Skipped (permission declined). The dashboard will show how to open the firewall later." -ForegroundColor Yellow }
}
$env:MULTILLM_FIREWALL_DONE = "1"

Say "Installing the background service (starts when you sign in)"
& $Py -m multillm service install --token $Token --join $Coord
if ($LASTEXITCODE -ne 0) { throw "Service install failed (see above)." }
Say "Done. This PC shows up on the dashboard (http://$Coord) within a few seconds."
