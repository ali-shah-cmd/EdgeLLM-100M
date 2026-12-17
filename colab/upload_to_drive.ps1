# Upload code and data to Google Drive with rclone (run on the laptop, PowerShell).
#
#   .\colab\upload_to_drive.ps1 zip               # <SSD>:\edgellm_code.zip   -> edgellm/edgellm_code.zip
#   .\colab\upload_to_drive.ps1 code              # repo: src, tools, colab  -> edgellm/code
#   .\colab\upload_to_drive.ps1 smoke             # <SSD>:\edgellm_smoke      -> edgellm/smoke
#   .\colab\upload_to_drive.ps1 data -Skip dclm,finepdfs_edu   # finished sources only (builds still running)
#   .\colab\upload_to_drive.ps1 data              # everything incl. manifest.json (after the build)
#   .\colab\upload_to_drive.ps1 check             # compare laptop vs Drive (MD5; reads all files)
#
# Safe to re-run at any time: rclone skips files that are already on Drive with the
# same size and time, and checks every upload's MD5. A file that was cut off mid-way
# (SSD disconnect, network) is uploaded again from the start on the next run.
# The SSD's drive letter does not matter: edgellm, edgellm_smoke and edgellm_code.zip are
# found on whichever drive has them (or pass -DataRoot / -SmokeRoot / -Zip yourself).
# The remote "gdrive" must be set up first:  rclone config  (see colab\README.md).
param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("zip", "code", "smoke", "data", "check")]
    [string]$What,
    [string]$Remote = "gdrive:edgellm",
    [string]$Repo = "",        # default: the folder that holds colab\
    [string]$DataRoot = "",    # default: find <drive>:\edgellm\manifest.json
    [string]$SmokeRoot = "",   # default: find <drive>:\edgellm_smoke\manifest.json
    [string]$Zip = "",         # default: find <drive>:\edgellm_code.zip
    [string[]]$Skip = @(),
    [string]$LogFile = (Join-Path $env:TEMP "edgellm_rclone.log")
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) {
    throw "rclone not found. Install it:  winget install Rclone.Rclone   (then open a new terminal)"
}
function Find-OnDrives([string]$rel) {
    foreach ($d in Get-PSDrive -PSProvider FileSystem) {
        if (-not $d.Root -or $d.Root.Length -gt 3) { continue }  # only drive letters like E:\
        $p = Join-Path $d.Root $rel
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}
function Need([string]$value, [string]$rel, [string]$what) {
    if ($value) { return $value }
    $p = Find-OnDrives $rel
    if (-not $p) { throw "Could not find $rel on any drive. Is the SSD plugged in? (or pass the path yourself)" }
    Write-Host "Found $what at $p" -ForegroundColor Green
    return $p
}
$common = @("--transfers", "2", "--checkers", "8", "--drive-chunk-size", "128M",
            "--retries", "20", "--low-level-retries", "50", "--stats", "30s", "--progress",
            "--drive-stop-on-upload-limit", "--log-file", $LogFile, "--log-level", "INFO")

$dataFilter = @("--filter", "- *.partial", "--filter", "- *.tmp")
foreach ($s in $Skip) {
    $dataFilter += @("--filter", "- /build/train/*/$s.bin", "--filter", "- /build/heldout/$s.bin")
}
if ($Skip.Count -gt 0) { $dataFilter += @("--filter", "- /manifest.json") }  # manifest only when complete
$dataFilter += @("--filter", "+ /build/train/**.bin", "--filter", "+ /build/heldout/*.bin",
                 "--filter", "+ /tokenizer/**", "--filter", "+ /manifest.json", "--filter", "- **")

switch ($What) {
    "zip" {
        $Zip = Need $Zip "edgellm_code.zip" "the code zip"
        rclone copy $Zip $Remote @common
    }
    "code" {
        if (-not $Repo) { $Repo = Split-Path -Parent $PSScriptRoot }
        rclone sync $Repo "$Remote/code" @common `
            --filter "- __pycache__/**" --filter "- old_scripts/**" `
            --filter "+ /src/**" --filter "+ /tools/**" --filter "+ /colab/**" --filter "- **"
    }
    "smoke" {
        $SmokeRoot = Split-Path -Parent (Need "$(if ($SmokeRoot) { Join-Path $SmokeRoot 'manifest.json' })" "edgellm_smoke\manifest.json" "the smoke data")
        if (-not (Test-Path "$SmokeRoot\manifest.json")) {
            throw "$SmokeRoot\manifest.json missing: run  python colab\make_smoke_subset.py --dst $SmokeRoot  first"
        }
        rclone copy $SmokeRoot "$Remote/smoke" @common
    }
    "data" {
        $DataRoot = Split-Path -Parent (Need "$(if ($DataRoot) { Join-Path $DataRoot 'manifest.json' })" "edgellm\manifest.json" "the data")
        if ($Skip.Count -eq 0 -and -not (Test-Path "$DataRoot\manifest.json")) {
            Write-Warning "$DataRoot\manifest.json missing: run  python colab\manifest.py make --root $DataRoot  (Colab needs it)"
        }
        rclone copy $DataRoot "$Remote/data" @common @dataFilter
    }
    "check" {
        $DataRoot = Split-Path -Parent (Need "$(if ($DataRoot) { Join-Path $DataRoot 'manifest.json' })" "edgellm\manifest.json" "the data")
        $SmokeRoot = Split-Path -Parent (Need "$(if ($SmokeRoot) { Join-Path $SmokeRoot 'manifest.json' })" "edgellm_smoke\manifest.json" "the smoke data")
        rclone check $DataRoot "$Remote/data" --one-way --checkers 4 @dataFilter
        if (Test-Path "$SmokeRoot\manifest.json") { rclone check $SmokeRoot "$Remote/smoke" --one-way }
    }
}
if ($LASTEXITCODE -ne 0) { Write-Warning "rclone exited with $LASTEXITCODE (see $LogFile); run the same command again" }
