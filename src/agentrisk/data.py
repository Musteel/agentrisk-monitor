"""File I/O, split integrity and a checksum-verified public research data download."""

import hashlib
import json
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import ValidationError

from .schema import Case, Labelled, Membership, Record

REVISION = "8aad17eb835bde22a8d093e0c8f12734d2f1881a"
SOURCE = f"https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027/resolve/{REVISION}"
CHECKSUMS = {
    "data/train.jsonl": "6b29bd16a1a41d22db78fabe0e77eb4ca64e10ccc7f57216f83c3e09c21bc08b",
    "data/dev.jsonl": "27922c8974c458d6dd481eba5d8a3a99f2ceca63fef5863030e38543fa8b9dd8",
    "metadata/split_manifest.jsonl": "239f8e041b8a9694b6853f1db9bc3d8fa6b95b27d0c6acdfa90adc8a35dc2c99",
}
T = TypeVar("T", bound=Record)


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in CHECKSUMS.items():
        path = directory / Path(name).name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{path} differs from the snapshot. Choose an empty directory.")
            continue
        response = httpx.get(f"{SOURCE}/{name}", follow_redirects=True, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"checksum failed for {name}")
        with path.open("xb") as file:
            file.write(response.content)


def read_rows(path: Path, schema: type[T]) -> list[T]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                row = schema.model_validate_json(line)
            except ValidationError:
                raise ValueError(f"{path}:{i} invalid {schema.__name__} row") from None
            if row.example_id in seen:
                raise ValueError(f"{path}:{i} repeated example_id")
            seen.add(row.example_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_groups(rows: list[Case], manifest: list[Membership], split: str) -> list[str]:
    by_id, owners = {}, {}
    for item in manifest:
        if owners.setdefault(item.scenario_group, item.split) != item.split:
            raise ValueError("scenario crosses train and dev")
        if item.example_id in by_id:
            raise ValueError("duplicate ID in manifest")
        by_id[item.example_id] = item
    ids = {row.example_id for row in rows}
    if len(ids) != len(rows) or ids != {k for k, v in by_id.items() if v.split == split}:
        raise ValueError(f"IDs must match the complete {split} split exactly")
    return [by_id[row.example_id].scenario_group for row in rows]


def dataset(directory: Path, split: str) -> tuple[list[Labelled], list[str]]:
    if split not in ("train", "dev"):
        raise ValueError("unknown split")
    manifest = read_rows(directory / "split_manifest.jsonl", Membership)
    rows = read_rows(directory / f"{split}.jsonl", Labelled)
    return rows, split_groups(rows, manifest, split)
