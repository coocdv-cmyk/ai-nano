from pathlib import Path

from omega_g.forge import build, write
from omega_g.schema import verify_manifest

SEALED = Path(__file__).resolve().parents[2] / "EXPERIMENTS" / "EXP-009-n0-benchmark" / "task_suite" / "v1"


def test_forge_is_deterministic_schema_valid_and_leak_clean():
    a, sa = build(12, seed=1, sealed=SEALED)
    b, _ = build(12, seed=1, sealed=SEALED)
    assert sa.generated == 12 and sa.accepted == 12
    assert sa.invalid_schema == sa.leak_rejected == 0
    assert [e.to_json() for e in a] == [e.to_json() for e in b]
    assert {e.task_family for e in a} == {"ledger", "physics", "abstention"}
    assert {e.lang for e in a} == {"en", "ar"}
    for e in a:
        assert e.validate() == []
        assert e.verdict == "pass" and e.leak_check == "clean"
        assert e.synthetic_trace is True and e.teacher == "synthetic"
        assert len(e.exec_log_sha256) == 64
        assert e.messages[-1]["role"] == "assistant"


def test_forge_rejects_a_task_that_leaks_the_sealed_suite(tmp_path):
    ex, _ = build(1, seed=1, sealed=SEALED)
    question = ex[0].messages[1]["content"]
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "copied.md").write_text("A distinct marker. " + question, encoding="utf-8")
    kept, stats = build(3, seed=1, sealed=sealed)
    assert stats.leak_rejected >= 1
    assert stats.accepted + stats.leak_rejected + stats.invalid_schema == 3
    assert all(e.leak_check == "clean" for e in kept)


def test_write_manifest_round_trips_and_counts_accepted_without_execution(tmp_path):
    manifest = write(12, seed=3, out_dir=tmp_path / "shards", sealed=SEALED)
    assert verify_manifest(tmp_path / "shards") == []
    assert manifest["accepted_without_execution"] == 0
    assert manifest["stats"]["accepted"] == 12
    assert manifest["total_examples"] == 12
    assert manifest["shards"][0]["examples"] == 12
