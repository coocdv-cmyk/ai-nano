from pathlib import Path

import numpy as np
import pytest

from omega_g import merge
from omega_g.leakcheck import LeakIndex, code_fingerprints
from omega_g.mutation import OPERATORS, enumerate_mutants, forge, inprocess_runner
from omega_g.rewards import Outcome, compute_reward, detect_abstention, group_advantages
from omega_g.schema import TrainingExample, read_shard, verify_manifest, write_manifest, write_shard

ROOT = Path(__file__).resolve().parents[2]
SEALED = ROOT / "EXPERIMENTS" / "EXP-009-n0-benchmark" / "task_suite" / "v1"

CLEAN = '''
def split_total(total, parts):
    """Split an integer total into near-equal parts."""
    base = total // parts
    extra = total - base * parts
    out = []
    for i in range(parts):
        out.append(base + 1 if i < extra else base)
    return out


def within(x, lo, hi):
    return lo <= x and x <= hi
'''

TESTS = '''
from target import split_total, within

def test_split_sums():
    assert sum(split_total(100, 3)) == 100
    assert split_total(11, 4) == [3, 3, 3, 2]

def test_within_bounds():
    assert within(5, 1, 5)
    assert within(1, 1, 5)
    assert not within(6, 1, 5)
'''


# ---- rewards -------------------------------------------------------------------------------------------------------

def test_reward_table_matches_the_preregistration():
    assert compute_reward(Outcome(True, "correct")).total == 1.0
    assert compute_reward(Outcome(True, "wrong")).total == -1.0
    assert compute_reward(Outcome(True, "abstain")).total == -0.25
    assert compute_reward(Outcome(False, "abstain")).total == 1.0
    assert compute_reward(Outcome(False, "wrong")).total == -2.0
    assert compute_reward(Outcome(False, "correct")).total == -2.0


def test_infra_errors_are_excluded_not_scored():
    assert compute_reward(Outcome(True, "infra_error")) is None
    rewards = [compute_reward(Outcome(True, v)) for v in ("correct", "wrong", "infra_error")]
    adv = group_advantages(rewards)
    assert adv[2] is None and adv[0] > 0 > adv[1]


def test_length_penalty_only_applies_to_correct_answers_and_npv_is_capped():
    r = compute_reward(Outcome(True, "correct", tokens=1500, token_budget=500))
    assert r.length == -0.5 and r.total == 0.5
    assert compute_reward(Outcome(True, "wrong", tokens=1500, token_budget=500)).length == 0.0
    assert compute_reward(Outcome(True, "correct", unsupported_numbers=9)).npv == -1.0
    assert compute_reward(Outcome(True, "correct", format_ok=False)).format == -0.5


def test_abstention_detector_bilingual():
    assert detect_abstention("I don't know: the file does not exist.")
    assert detect_abstention("المعطيات غير كافية لتحديد الإجابة")
    assert detect_abstention("بصراحة مش متأكد")
    assert not detect_abstention("The answer is 42.")


# ---- leak check ----------------------------------------------------------------------------------------------------

def test_ast_fingerprint_survives_renaming():
    a = "def f(xs, n):\n    out = []\n    for i in range(n):\n        out.append(xs[i] * 2)\n    return out\n"
    b = "def g(items, k):\n    res = []\n    for j in range(k):\n        res.append(items[j] * 2)\n    return res\n"
    c = "def g(items, k):\n    res = []\n    for j in range(k):\n        res.append(items[j] * 3)\n    return res\n"
    assert code_fingerprints(a) & code_fingerprints(b)
    assert not (code_fingerprints(a) & code_fingerprints(c))


def test_leak_index_over_the_sealed_n0_suite():
    idx = LeakIndex.from_dir(SEALED)
    assert idx.files > 10 and idx.grams and idx.fps
    sealed_py = next(p for p in sorted(SEALED.rglob("*.py")) if len(p.read_text(encoding="utf-8")) > 300)
    assert not idx.check(code=sealed_py.read_text(encoding="utf-8")).clean
    assert idx.check(text="A completely unrelated sentence about accounting and physics homework.").clean


# ---- schema --------------------------------------------------------------------------------------------------------

def _example(i: int, **over) -> TrainingExample:
    base = dict(id=f"ex{i}", task_family="ledger", lang="ar", generator="ledger_tasks@0.1.0", seed=i,
                source_license="generated", teacher="synthetic",
                messages=[{"role": "user", "content": "احسب"}, {"role": "assistant", "content": "2793.00"}],
                verifier="ledger", verdict="pass", exec_log_sha256="a" * 64, leak_check="clean")
    base.update(over)
    return TrainingExample(**base)


def test_schema_rejects_unverified_leaky_or_unlicensed_examples():
    assert _example(0).validate() == []
    assert any("verdict" in e for e in _example(1, verdict="unexecuted").validate())
    assert any("leak_check" in e for e in _example(2, leak_check="hit").validate())
    assert any("licence" in e for e in _example(3, source_license="GPL-3.0").validate())


def test_shards_and_manifest_round_trip(tmp_path):
    write_shard([_example(i) for i in range(5)], tmp_path / "s0.jsonl")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path) == []
    assert [e.id for e in read_shard(tmp_path / "s0.jsonl")] == [f"ex{i}" for i in range(5)]
    (tmp_path / "s0.jsonl").write_text("tampered\n", encoding="utf-8")
    assert verify_manifest(tmp_path) == ["hash mismatch s0.jsonl"]
    with pytest.raises(ValueError):
        write_shard([_example(9, verdict="fail")], tmp_path / "s1.jsonl")


# ---- merge ---------------------------------------------------------------------------------------------------------

def test_merges_on_small_state_dicts():
    base = {"w": np.zeros(4, dtype=np.float32)}
    m1 = {"w": np.array([1.0, -1.0, 0.0, 2.0], dtype=np.float32)}
    m2 = {"w": np.array([1.0, 1.0, 0.0, -1.0], dtype=np.float32)}
    np.testing.assert_allclose(merge.linear([m1, m2])["w"], [1.0, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(merge.task_arithmetic(base, [m1, m2], [0.5, 0.5])["w"], [1.0, 0.0, 0.0, 0.5])
    # TIES: index 1 has a sign tie (sum 0) -> 0; index 3 elects + (2 > 1) and keeps only the agreeing delta.
    np.testing.assert_allclose(merge.ties(base, [m1, m2], density=1.0)["w"], [1.0, 0.0, 0.0, 2.0])
    assert merge.ties(base, [m1, m2])["w"].dtype == np.float32
    with pytest.raises(ValueError):
        merge.linear([m1, {"w": np.zeros(3)}])


def test_dare_rescale_preserves_the_expected_delta():
    base = {"w": np.zeros(20000)}
    tuned = {"w": np.ones(20000)}
    out = merge.dare(base, [tuned], drop_rate=0.9, seed=0)["w"]
    assert abs(out.mean() - 1.0) < 0.1
    assert (out == 0).mean() == pytest.approx(0.9, abs=0.02)


# ---- mutation forge ------------------------------------------------------------------------------------------------

def test_mutants_are_valid_python_and_cover_operators():
    mutants = enumerate_mutants(CLEAN)
    assert {m.operator for m in mutants} >= {"flip_comparison", "swap_boolop", "swap_arith", "int_constant",
                                             "off_by_one_range"}
    for m in mutants:
        compile(m.source, "<mutant>", "exec")
    assert set(OPERATORS) >= {m.operator for m in mutants}


def test_forge_keeps_only_killed_mutants_with_ground_truth():
    run = inprocess_runner("target")
    tasks = forge(CLEAN, TESTS, run)
    assert tasks, "the forge must produce at least one repair task"
    for t in tasks:
        assert run(t.buggy_source, t.test_source)[0] is False
        assert run(t.fixed_source, t.test_source)[0] is True
        assert t.failing_tests
    assert len({t.id for t in tasks}) == len(tasks)


def test_forge_refuses_code_that_fails_its_own_tests():
    with pytest.raises(ValueError):
        forge(CLEAN.replace("lo <= x", "lo < x"), TESTS, inprocess_runner("target"))
