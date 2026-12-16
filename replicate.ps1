# One-command CPU replication script for SONAPSE-SUPERMIX-TRANSFER
$ErrorActionPreference = "Stop"
Write-Host "1. Verifying SHA-256 manifests..."
python src/generate_manifests.py
Write-Host "2. Running sealed OOD evaluation (5 seeds x 3 splits x 5 regimes)..."
python src/train_and_eval.py --sealed
Write-Host "Replication complete. See results/sealed_results_registry.json"
