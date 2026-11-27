"""batch.py against a fake client: parse, retry of a failed request in a second batch, standard and billed cost."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pydantic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch  # noqa: E402
import llm  # noqa: E402


class Verdict(pydantic.BaseModel):
    score: Literal[1, 2, 3, 4, 5]


def line(cid, text, tokens_in=1000, cached=0, out=50):
    body = {"output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": tokens_in, "input_tokens_details": {"cached_tokens": cached},
                      "output_tokens": out}}
    return json.dumps({"custom_id": cid, "response": {"status_code": 200, "body": body}})


class FakeClient:
    """Each batch returns the next canned output file; records the custom_ids submitted."""

    def __init__(self, *outputs):
        self.outputs, self.submitted = list(outputs), []
        self.files = SimpleNamespace(create=self._create, content=lambda fid: SimpleNamespace(text=fid))
        self.batches = SimpleNamespace(create=self._batch, retrieve=self._retrieve)

    def _create(self, file, purpose):
        ids = [json.loads(l)["custom_id"] for l in file[1].getvalue().decode().splitlines()]
        self.submitted.append(ids)
        return SimpleNamespace(id="file")

    def _batch(self, **kwargs):
        return SimpleNamespace(id=f"b{len(self.submitted)}")

    def _retrieve(self, bid):
        return SimpleNamespace(status="completed", request_counts=None, output_file_id=self.outputs.pop(0))


def test_run_retries_failures_and_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "RUNS", tmp_path)
    oai = FakeClient("\n".join([line("a", '{"score": 5}'), line("b", "not json")]),  # c errored: absent
                     "\n".join([line("b", '{"score": 2}'), line("c", '{"score": 4}')]))
    req = {cid: ("gpt-6.2-sol", "rubric", "reply", Verdict, {}) for cid in "abc"}
    res = batch.run("t", req, oai=oai)
    assert oai.submitted == [["a", "b", "c"], ["b", "c"]]
    assert {k: r.parsed.score for k, r in res.items()} == {"a": 5, "b": 2, "c": 4}
    assert [res[k].attempts for k in "abc"] == [1, 2, 2]
    one = llm.cost_sgd("gpt-6.2-sol", 1000, 0, 50)
    assert abs(res["b"].sgd - 2 * one) < 1e-12 and abs(res["b"].billed - one) < 1e-12
    row = llm.log_row(res["a"], id=1, arm="x", split="y", stage=3, pred=5, gold=None)
    assert row["latency_ms"] is None and row["sgd_billed"] == round(one / 2, 8)


def test_pipeline_run_batch_writes_three_rows_per_message(tmp_path, monkeypatch):
    import pipeline

    def fake_run(name, requests, oai=None):
        out = {}
        for cid, (_, _, _, schema, _) in requests.items():
            parsed = (schema(intent="pay", confidence=0.9) if schema is pipeline.Classification
                      else schema(reply="hi"))
            out[cid] = llm.Result(parsed=parsed, attempts=1, tokens_in=10, latency_ms=None, sgd=0.01)
            out[cid].billed = 0.005
        return out

    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    monkeypatch.setattr(batch, "run", fake_run)
    pipeline.run_batch("hard", "flagship")
    log = [json.loads(l) for l in (tmp_path / "flagship-hard.jsonl").read_text().splitlines()]
    assert len(log) == 150 and [r["stage"] for r in log[:3]] == [1, 2, 3]
    assert all(r["latency_ms"] is None for r in log if r["stage"] != 2)
    assert log[2]["pred"] == "hi" and log[2]["kb"] == pipeline.retrieve("pay")


def test_judge_run_scores_replies_only(tmp_path, monkeypatch):
    from eval import judge

    (tmp_path / "runs").mkdir()
    rows = [{"id": "hard-01", "split": "hard", "stage": 3, "pred": None, "kb": []},
            {"id": "hard-03", "split": "hard", "stage": 3, "pred": "Tap Bills.", "kb": ["bills.md"]}]
    (tmp_path / "runs" / "small-hard.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def fake_run(name, requests, oai=None):
        assert list(requests) == ["hard-03"] and "Tap Bills." in requests["hard-03"][2]
        r = llm.Result(parsed=judge.Verdict(reason="ok", score=4), attempts=1, latency_ms=None, sgd=0.002)
        r.billed = 0.001
        return {"hard-03": r}

    monkeypatch.setattr(judge, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "run", fake_run)
    out = judge.judge_run("small-hard")
    assert [(o["id"], o["arm"], o["split"], o["pred"]) for o in out] == [("hard-03", "judge", "small-hard", 4)]
    assert (tmp_path / "runs" / "judge-small-hard.jsonl").exists()


def test_cache_write_priced_and_breakpoint_body():
    # astra: 100 plain input, 1000 cached, 500 written, 10 out
    usd = (100 * 8.00 + 1000 * 0.40 + 500 * 10.00 + 10 * 40.00) / 1e6
    assert abs(llm.cost_sgd("gpt-6.2-astra", 1600, 1000, 10, 500) - usd * 1.29089) < 1e-12
    b = batch.body("m", "INST", "msg", Verdict, breakpoint=True)
    assert "instructions" not in b and b["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert b["input"][1] == {"role": "user", "content": "msg"}
    assert batch.body("m", "INST", "msg", Verdict)["instructions"] == "INST"


def test_submit_resumes_saved_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "RUNS", tmp_path)
    (tmp_path / "batch-t-1.id").write_text("saved")
    assert batch.submit("t-1", {}, oai=None) == "saved"
