# 00_check_disk.ps1 — verify enough space before large datasets/checkpoints.
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$minGb = 20
$drive = Get-PSDrive -Name D -PSProvider FileSystem -ErrorAction Stop
$freeGb = [math]::Round($drive.Free / 1GB, 2)
Write-Host "D: free space: $freeGb GB (minimum requested: $minGb GB)"
if ($drive.Free / 1GB -lt $minGb) {
    throw "Not enough free space on D:."
}
Write-Host "Repo: $repo"
