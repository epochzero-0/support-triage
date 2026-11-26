import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return data.load()


@pytest.fixture(scope="module")
def written():
    return {name: data.read_jsonl(data.DATA / f"{name}.jsonl") for name in ("train", "dev", "test")}


def ids(rows):
    return [r["id"] for r in rows]


def test_split_is_deterministic(rows):
    a, b = data.split_eval(rows), data.split_eval(rows)
    assert [ids(s) for s in a] == [ids(s) for s in b]


def test_seed_changes_split(rows):
    assert ids(data.split_eval(rows, seed=1)[2]) != ids(data.split_eval(rows, seed=2)[2])


def test_written_files_match_a_rebuild(rows, written):
    rest, dev, test = data.split_eval(rows)
    assert sorted(ids(dev)) == ids(written["dev"])
    assert sorted(ids(test)) == ids(written["test"])


def test_sizes_per_intent(written):
    for name, n in [("test", data.N_TEST), ("dev", data.N_DEV)]:
        counts = Counter(r["intent"] for r in written[name])
        assert len(counts) == 26
        assert set(counts.values()) == {n}


def test_no_id_overlap(written):
    train, dev, test = (set(ids(written[n])) for n in ("train", "dev", "test"))
    assert not (train & dev or train & test or dev & test)


def test_no_near_duplicates_in_train(written):
    assert not data.near_dup_mask(written["train"], written["dev"] + written["test"]).any()


def test_no_near_duplicates_between_dev_and_test(written):
    assert not data.near_dup_mask(written["dev"], written["test"]).any()


def test_frozen_hashes_match():
    lines = (data.DATA / "FROZEN.sha256").read_text().splitlines()
    frozen = {name: digest for digest, name in (line.split() for line in lines)}
    assert set(frozen) == {"test.jsonl", "hard.jsonl"}
    for name, digest in frozen.items():
        assert hashlib.sha256((data.DATA / name).read_bytes()).hexdigest() == digest, name


KB = Path(__file__).resolve().parents[1] / "kb"


def test_every_intent_maps_to_kb_entries(written):
    intent_map = json.loads((KB / "intent_map.json").read_text(encoding="utf-8"))
    entries = {p.name for p in KB.glob("*.md")}
    assert set(intent_map) == {r["intent"] for r in written["test"]}
    assert all(intent_map.values())
    mapped = {name for names in intent_map.values() for name in names}
    assert mapped == entries  # no missing file, no orphan entry
    assert 15 <= len(entries) <= 25


def test_every_kb_entry_names_its_source():
    for path in KB.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert re.search(r"^Modelled on: .*", text, re.M), path.name
        assert "https://" in text.split("\n\n")[1], path.name
        assert "—" not in text, path.name  # no em dashes in tracked prose


def test_filter_drops_twins_and_keeps_others():
    held = [{"text": "I want a compensation, how can I receive it?"}]
    pool = [
        {"text": "i want a compensation where do i receive it"},  # 0.16 from held
        {"text": "i need to activate an tablet will you help me"},
    ]
    kept, dropped = data.filter_pool(pool, held)
    assert dropped == 1 and kept == pool[1:]
