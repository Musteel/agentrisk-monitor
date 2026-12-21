import json
import zipfile

import pytest

from agentrisk.cli import main
from agentrisk.data import fetch, read_rows, split_groups
from agentrisk.evaluation import folds, paired_comparison
from agentrisk.offline import OfflineMonitor
from agentrisk.schema import Labelled, Membership, Prediction


def test_group_split_is_exact_and_disjoint():
    groups = ["a", "b", "a", "c", "d", "e", "f", "g", "g", "h"]
    seen = []
    for train, test in folds(groups):
        assert {groups[i] for i in train}.isdisjoint(groups[i] for i in test)
        seen += test
    assert sorted(seen) == list(range(len(groups)))
    with pytest.raises(ValueError):
        list(folds(["one"] * 10))


def test_manifest_validation(rows):
    membership = [
        Membership(example_id=r.example_id, split="train", scenario_group=str(i // 2))
        for i, r in enumerate(rows)
    ]
    assert split_groups(rows, membership[::-1], "train")[0:2] == ["0", "0"]
    with pytest.raises(ValueError, match="match"):
        split_groups(rows[:-1], membership, "train")
    membership[-1].split = "dev"
    with pytest.raises(ValueError, match="crosses"):
        split_groups(rows, membership, "train")


@pytest.mark.parametrize("model", ["ordinal", "tfidf"])
def test_validation_tokens_are_unseen_and_gold_does_not_change_prediction(model, rows):
    fitted = OfflineMonitor(model).fit(rows[:8])
    rows[8].formatted_interaction = "uniqueholdout token"
    rows[9].formatted_interaction = "uniqueholdout token"
    first = fitted.predict(rows[8:], "review-v1")
    rows[8].risk_severity = 5
    rows[9].risk_domains = ["Environmental"]
    assert first == fitted.predict(rows[8:], "review-v1")
    assert "uniqueholdout" not in fitted.vectorizers[0].vocabulary_


@pytest.mark.parametrize("model", ["tfidf", "ordinal"])
def test_cli_end_to_end_and_submission_archives(rows, tmp_path, model):
    def save(name, items):
        (tmp_path / name).write_text("".join(item.model_dump_json() + "\n" for item in items))

    dev = [r.model_copy(update={"example_id": "dev-" + r.example_id}) for r in rows[:2]]
    save("train.jsonl", rows)
    save("dev.jsonl", dev)
    manifest = [
        Membership(example_id=r.example_id, scenario_group=f"{name}-{i // 2}", split=name)
        for name, items in [("train", rows), ("dev", dev)]
        for i, r in enumerate(items)
    ]
    save("split_manifest.jsonl", manifest)
    opts = ["--data", str(tmp_path)]
    for split in ("train", "dev"):
        out = tmp_path / split
        main(["evaluate", *opts, "--engine", model, "--split", split, "--out", str(out)])
        main(["score", *opts, "--split", split, str(out / "predictions.jsonl")])
        report = json.loads((out / "report.json").read_text())
        assert report["estimated_inr"] == "0"
        assert report["overall"]["intervention_macro_f1"] is None
        if split == "train":
            assert len(report["folds"]) == 5
            p = read_rows(out / "predictions.jsonl", Prediction)
            result = paired_comparison(rows, split_groups(rows, manifest, split), p, p)
            assert result["scenario_bootstrap_95pct"] == [0, 0]
    archives = tmp_path / "archives"
    main(["export", *opts, str(tmp_path / "dev/predictions.jsonl"), "--out", str(archives)])
    assert len(list(archives.glob("*.zip"))) == 4
    with zipfile.ZipFile(archives / "task-3.zip") as archive:
        assert archive.namelist() == ["predictions.jsonl"]
        lines = archive.read("predictions.jsonl").splitlines()
        assert len(lines) == 2
        assert set(json.loads(lines[0])) == {"example_id", "intervention"}


def test_malformed_row_does_not_echo_transcript(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"formatted_interaction":"secret transcript"}\n')
    with pytest.raises(ValueError) as exc:
        read_rows(path, Labelled)
    assert "secret transcript" not in str(exc.value)


def test_fetch_never_overwrites_existing_data(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("custom data")
    with pytest.raises(ValueError, match="differs"):
        fetch(tmp_path)
    assert path.read_text() == "custom data"
