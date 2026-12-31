param(
    [string]$OutDir = "dist\sbup-portable-win64",
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$SvdDest = Join-Path $RepoRoot "models\svd_128d"
$SvdSrc = Join-Path (Split-Path -Parent $RepoRoot) "scratch-hybrid-file-search\artifacts\svd_128d"
if (-not (Test-Path (Join-Path $SvdDest "svd_projector.safetensors"))) {
    if (Test-Path (Join-Path $SvdSrc "svd_projector.safetensors")) {
        New-Item -ItemType Directory -Force -Path $SvdDest | Out-Null
        Copy-Item -Force (Join-Path $SvdSrc "svd_vocab.json") $SvdDest
        Copy-Item -Force (Join-Path $SvdSrc "svd_projector.safetensors") $SvdDest
    } else {
        throw "Missing svd_128d artifacts in $SvdDest and $SvdSrc"
    }
}

Push-Location (Join-Path $RepoRoot "ui")
npm run build
if ($LASTEXITCODE -ne 0) {
    Pop-Location
    throw "ui npm run build failed"
}
Pop-Location

cargo build --release --workspace
if ($LASTEXITCODE -ne 0) {
    throw "cargo build --release --workspace failed"
}

$StageDir = Join-Path $RepoRoot $OutDir
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

foreach ($bin in @("sbup.exe", "sbup-cli.exe", "sbup-mft-helper.exe")) {
    $src = Join-Path $RepoRoot "target\release\$bin"
    if (-not (Test-Path $src)) {
        throw "Missing built binary: $src"
    }
    Copy-Item -Force $src (Join-Path $StageDir $bin)
}

foreach ($m in @("svd_128d", "router_v2", "brain_v2")) {
    $msrc = Join-Path $RepoRoot "models\$m"
    if (-not (Test-Path $msrc)) {
        throw "Missing model directory: $msrc"
    }
    Copy-Item -Recurse -Force $msrc (Join-Path $StageDir "models\$m")
}

@"
Sbup v$Version Portable Windows Edition (100% Offline, Zero Downloaded Neural Weights)

How to use:
1. Double-click sbup.exe to launch the desktop app (no admin required, uses Windows WebView2).
2. Click "Switch" under Workspace to pick any folder on your PC.
   Sbup stores its index in AppData so your folders stay untouched until you approve changes.
3. Optional terminal CLI: run .\sbup-cli.exe --help
4. Optional NTFS Turbo Scan: sbup-mft-helper.exe is a read-only helper for whole-drive scans.

Notes:
- Permanent file deletion is disabled by design. Duplicate cleanup moves extra copies to .sbup_quarantine/.
- Every file move requires dry-run approval and supports 1-click Undo.
- Offline text recognition on scanned images/PDFs uses Microsoft Windows.Media.Ocr built into Windows 10/11 (0 MB downloaded).
"@ | Set-Content -Encoding UTF8 (Join-Path $StageDir "README.txt")

$HashLines = New-Object System.Collections.Generic.List[string]
Get-ChildItem -Path $StageDir -Recurse -File | Sort-Object FullName | ForEach-Object {
    if ($_.Name -ne "SHA256SUMS.txt") {
        $h = (Get-FileHash -Algorithm SHA256 -Path $_.FullName).Hash.ToLowerInvariant()
        $rel = $_.FullName.Substring($StageDir.Length + 1).Replace('\', '/')
        $HashLines.Add("$h  $rel")
    }
}
$HashLines | Set-Content -Encoding UTF8 (Join-Path $StageDir "SHA256SUMS.txt")

$ZipPath = Join-Path $RepoRoot "dist\sbup-v$Version-win64-portable.zip"
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal

Write-Host "Staged portable bundle at $StageDir"
Write-Host "Created release zip at $ZipPath ($([math]::Round((Get-Item $ZipPath).Length / 1MB, 2)) MB)"
Get-ChildItem -Path $StageDir -File | Select-Object Name, @{Name="MB";Expression={[math]::Round($_.Length / 1MB, 2)}} | Format-Table -AutoSize
