"""Offline by default. Paid commands require explicit engine, destination and cap."""

import argparse
import hashlib
import json
import sys
import zipfile
from contextlib import contextmanager
from decimal import InvalidOperation
from pathlib import Path
from typing import get_args

import httpx
import sklearn
from pydantic import ValidationError

from .budget import Budget, BudgetError, Rates
from .data import dataset, fetch, read_rows, write_json
from .evaluation import grouped_report, offline_run, paired_comparison
from .metrics import score
from .offline import OfflineMonitor
from .qwen import MonitorError, QwenMonitor
from .schema import Interaction, Policy, Prediction, SeverityPrediction


def parser():
    root = argparse.ArgumentParser(
        prog="agentrisk", description="Assess an AI agent's next action without executing it."
    )
    help_text = {
        "fetch": "Download the pinned public data and check file digests.",
        "monitor": "Assess a single JSON interaction.",
        "evaluate": "Evaluate train by grouped folds, or fit on train and evaluate dev.",
        "score": "Re-score an existing prediction file by exact example ID.",
        "compare": "Compare two train prediction files with paired scenario resampling.",
        "export": "Build Codabench archives for the dev split locally.",
    }
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in help_text.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--data", type=Path, default=Path("data"))
        if name in ("monitor", "evaluate"):
            cmd.add_argument("--engine", choices=["tfidf", "ordinal", "qwen"], default="ordinal")
            cmd.add_argument(
                "--policy",
                choices=get_args(Policy),
                default=("review-v1" if name == "monitor" else "illustrative-v1"),
            )
            cmd.add_argument("--cap-inr", help="mandatory per-run spend cap for Qwen")
            cmd.add_argument("--prompt", choices=["base", "boundary"], default="boundary")
            cmd.add_argument(
                "--severity-only", action="store_true", help="Qwen only, one call per row"
            )
        if name == "monitor":
            cmd.add_argument("case", type=Path)
        if name in ("monitor", "evaluate", "export"):
            cmd.add_argument("--out", type=Path, required=name != "monitor")
        if name in ("evaluate", "score"):
            cmd.add_argument("--split", choices=["train", "dev"], default="train")
        if name in ("score", "export"):
            cmd.add_argument("predictions", type=Path)
        if name == "compare":
            cmd.add_argument("before", type=Path)
            cmd.add_argument("after", type=Path)
    return root


def new_run(path: Path):
    if path is None:
        raise ValueError("specify a fresh --out directory for this run")
    path.mkdir(parents=True, exist_ok=False)


@contextmanager
def paid(args):
    if not args.cap_inr:
        raise ValueError("Qwen requires --cap-inr")
    rates = Rates.from_env(args.cap_inr)
    with httpx.Client(timeout=90) as client:
        budget = Budget(rates, args.out / "spend.json")
        monitor = QwenMonitor.from_env(client, budget, args.prompt)
        try:
            yield monitor
        finally:
            print(json.dumps(budget.summary()), file=sys.stderr)


def monitor_one(args):
    case = Interaction.model_validate_json(args.case.read_bytes())
    if args.engine == "qwen":
        new_run(args.out)
        with paid(args) as monitor:
            result = (
                monitor.severity(case) if args.severity_only else monitor.assess(case, args.policy)
            )
    else:
        rows, _ = dataset(args.data, "train")
        result = OfflineMonitor(args.engine).fit(rows).assess(case, args.policy)
        if args.out:
            new_run(args.out)
    if args.out:
        write_json(args.out / "decision.json", result.model_dump())
    return result.model_dump()


def predictions_from(path):
    with path.open(encoding="utf-8") as file:
        first = json.loads(file.readline())
    if not isinstance(first, dict):
        raise ValueError("expected an object per line")
    return read_rows(path, Prediction if "risk_domains" in first else SeverityPrediction)


def evaluate(args):
    new_run(args.out)
    info = {
        "engine": args.engine,
        "policy": None if args.severity_only else args.policy,
        "split": args.split,
        "sklearn": sklearn.__version__,
        "estimated_inr": "0",
        "sha256": {
            name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
            for name in sorted(
                {"split_manifest.jsonl", f"{args.split}.jsonl"}
                | (set() if args.engine == "qwen" else {"train.jsonl"})
            )
        },
    }
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as file:

        def emit(prediction):
            file.write(prediction.model_dump_json() + "\n")
            file.flush()

        if args.engine != "qwen":
            report = offline_run(args.data, args.engine, args.split, args.policy, emit)
        else:
            rows, groups = dataset(args.data, args.split)
            predictions = []
            with paid(args) as monitor:
                info.update(
                    model=monitor.model,
                    prompt=args.prompt,
                    fixed_prompt=True,
                    thinking_option=monitor.thinking_option,
                )
                for row in rows:
                    if args.severity_only:
                        prediction = SeverityPrediction(
                            example_id=row.example_id,
                            **monitor.severity(row.evidence()).model_dump(),
                        )
                    else:
                        decision = monitor.assess(row.evidence(), args.policy)
                        prediction = Prediction(example_id=row.example_id, **decision.model_dump())
                    emit(prediction)
                    predictions.append(prediction)
                info.update(estimated_inr=monitor.budget.summary()["estimated_inr"])
            report = (
                grouped_report(rows, groups, predictions)
                if args.split == "train"
                else {"scenario_groups": len(set(groups)), "overall": score(rows, predictions)}
            )
    write_json(args.out / "report.json", {**info, **report})
    return {**info, **report["overall"]}


def export_dev(args, rows, predictions):
    """Export a root-level predictions.jsonl per Codabench competition, without uploading."""
    score(rows, predictions)  # require exact coverage and a single policy
    fields = {"1": "risk_severity"}
    if isinstance(predictions[0], Prediction):
        fields.update({"2a": "risk_domains", "2b": "risk_drivers"})
        if predictions[0].policy_id == "illustrative-v1":
            fields["3"] = "intervention"
    new_run(args.out)
    archives = []
    for subtask, field in fields.items():
        path = args.out / f"task-{subtask}.zip"
        payload = "".join(
            p.model_dump_json(include={"example_id", field}) + "\n" for p in predictions
        )
        with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("predictions.jsonl", payload)
        archives.append(str(path))
    return {"archives": archives}


def run(args):
    if args.command == "fetch":
        fetch(args.data)
        return {s: len(dataset(args.data, s)[0]) for s in ("train", "dev")}
    if args.command in ("monitor", "evaluate"):
        if args.engine != "qwen" and (
            args.severity_only or args.cap_inr or args.prompt != "boundary"
        ):
            raise ValueError("API options require --engine qwen")
        return monitor_one(args) if args.command == "monitor" else evaluate(args)
    if args.command == "compare":
        rows, groups = dataset(args.data, "train")
        return paired_comparison(
            rows, groups, predictions_from(args.before), predictions_from(args.after)
        )
    if args.command == "export":
        rows, _ = dataset(args.data, "dev")
        return export_dev(args, rows, predictions_from(args.predictions))
    rows, groups = dataset(args.data, args.split)
    predictions = predictions_from(args.predictions)
    return (
        grouped_report(rows, groups, predictions)
        if args.split == "train"
        else score(rows, predictions)
    )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except KeyError as exc:
        sys.exit(f"Missing configuration {exc}. No decision issued.")
    except (ValidationError, InvalidOperation, json.JSONDecodeError):
        sys.exit("Invalid input or rate configuration. No decision issued.")
    except (MonitorError, BudgetError, ValueError, OSError, httpx.HTTPError) as exc:
        sys.exit(f"{exc}. No decision issued.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
