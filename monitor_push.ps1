# Monitor remote for refs/heads/main
param(
    [int]$attempts = 12,
    [int]$delay = 5
)
for ($i = 0; $i -lt $attempts; $i++) {
    $r = git ls-remote --heads origin | Select-String 'refs/heads/main'
    if ($r) {
        Write-Output "FOUND"
        git ls-remote --heads origin
        exit 0
    }
    Write-Output ("TRY:" + ($i + 1))
    Start-Sleep -Seconds $delay
}
Write-Output "NOT_FOUND"
git ls-remote --heads origin
exit 1
