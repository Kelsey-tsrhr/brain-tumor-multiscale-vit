"""Offline checks of copied records; not a training reproduction."""
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    records = []
    for manifest in [ROOT / "provenance.json", ROOT / "provenance_supplement_20261201.json"]:
        records.extend(json.loads(manifest.read_text(encoding="utf-8"))["files"])
    check(len({record["path"] for record in records}) == len(records), "Duplicate provenance paths")
    for record in records:
        target = ROOT / record["path"]
        check(target.is_file(), f"Missing archived file: {target}")
        expected = record.get("archived_sha256", record["source_sha256"])
        check(hashlib.sha256(target.read_bytes()).hexdigest() == expected, f"Digest mismatch: {target}")
    for target in ROOT.rglob("*.py"):
        if ".git" not in target.parts:
            ast.parse(target.read_text(encoding="utf-8-sig"), filename=str(target))
    forbidden = {".pth", ".pt", ".ckpt", ".zip", ".doc", ".docx", ".pdf", ".jpg", ".jpeg", ".nii", ".dcm", ".pem", ".key"}
    for target in ROOT.rglob("*"):
        if not target.is_file() or ".git" in target.parts or "__pycache__" in target.parts:
            continue
        check(target.suffix.lower() not in forbidden, f"Unexpected asset: {target}")
        check(target.stat().st_size < 5 * 1024 * 1024, f"Large file: {target}")
        if target.suffix in {".py", ".md", ".json", ".csv", ".log", ".txt", ".ps1", ".tex", ".bib", ".ipynb"}:
            contents = target.read_text(encoding="utf-8-sig")
            check(not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", contents), f"Local path or credential marker in {target}")
    notebooks = list((ROOT / "notebooks/mnist").glob("*.ipynb"))
    check(len(notebooks) == 2, "Expected two learning notebooks")
    for notebook in notebooks:
        payload = json.loads(notebook.read_text(encoding="utf-8"))
        check(payload["nbformat"] == 4, f"Unexpected notebook format: {notebook}")
        for cell in payload["cells"]:
            check(not cell.get("attachments"), f"Embedded attachment in {notebook}")
            if cell["cell_type"] == "code":
                check(cell["execution_count"] is None and not cell["outputs"], f"Uncleared notebook: {notebook}")
                ast.parse("".join(cell["source"]), filename=str(notebook))
    result_root = ROOT / "results/clean_split"
    with (result_root / "experiment_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    check(len(table) == 5, "Expected five historical runs")
    for row in table:
        directory = result_root / "runs" / row["run"]
        metrics = json.loads((directory / "test_metrics.json").read_text())
        config = json.loads((directory / "config.json").read_text())
        matrix = metrics["confusion_matrix"]
        total = sum(map(sum, matrix))
        accuracy = sum(matrix[i][i] for i in range(len(matrix))) / total
        check(total == metrics["sample_count"] == config["split_sizes"]["test"] == 1037, "Sample count mismatch")
        check(math.isclose(accuracy, metrics["accuracy"], abs_tol=1e-12), "Accuracy/matrix mismatch")
        for key in ["accuracy", "macro_f1", "macro_auc_ovr"]:
            check(math.isclose(float(row[key]), metrics[key], abs_tol=1e-12), f"Summary mismatch: {row['run']} {key}")
        with (directory / "history.csv").open(encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
        best = max(history, key=lambda epoch: float(epoch["val_macro_f1"]))
        check(int(best["epoch"]) == metrics["best_epoch"], f"Best epoch mismatch: {row['run']}")
        check(math.isclose(float(best["val_macro_f1"]), metrics["best_validation_macro_f1"], abs_tol=1e-12), "Validation metric mismatch")
    incomplete = (ROOT / "results/original_runs/incomplete_seed43.log").read_text(encoding="utf-8")
    check("Epoch [15/20]" in incomplete and "Test loss:" not in incomplete, "Incomplete-run label needs review")
    print(f"PASS: {len(records)} source records, Python/notebook syntax, cleared notebook outputs, sensitive-file guard, five consistent historical summaries.")
    print("This does not verify historical source revisions, clinical validity, or externally supplied benchmark values.")


if __name__ == "__main__":
    main()
