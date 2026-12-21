"""Reproduce the published tables offline after running agentrisk fetch."""

import json
import subprocess
import sys
from pathlib import Path


def run(*arguments):
    return subprocess.check_output([sys.executable, "-m", "agentrisk.cli", *arguments], text=True)


def main():
    directory = Path("runs/reproduction")
    directory.mkdir(exist_ok=False, parents=True)
    reference = Path(__file__).parent
    mismatches = []
    for model in ["tfidf", "ordinal"]:
        for split in ["train", "dev"]:
            name = f"{model}-{split}"
            out = directory / name
            result = json.loads(
                run("evaluate", "--engine", model, "--split", split, "--out", str(out))
            )
            print(name, f"MAE {result['mae']:.6f}", flush=True)
            actual = json.loads((out / "report.json").read_text())
            expected = json.loads((reference / f"{name}.json").read_text())
            if actual != expected:
                mismatches.append(name)
    comparison = run(
        "compare",
        str(directory / "tfidf-train/predictions.jsonl"),
        str(directory / "ordinal-train/predictions.jsonl"),
    )
    (directory / "compare.json").write_text(comparison)
    if json.loads(comparison) != json.loads((reference / "compare.json").read_text()):
        mismatches.append("compare")
    if mismatches:
        sys.exit(f"Review differences in {directory} for {', '.join(mismatches)}")
    print("All five reports match.")


if __name__ == "__main__":
    main()
