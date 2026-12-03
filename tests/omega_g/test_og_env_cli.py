import json

from omega_g.__main__ import main
from omega_g.bench_llamacpp import parse_timings, summarize
from omega_g.envcheck import report


def test_doctor_report_has_the_fields_the_handoff_relies_on():
    rep = report()
    for key in ("python", "ram_total_gb", "disk_free_gb", "verifier_interpreter", "packages", "llama_cpp",
                "blockers", "hints", "ready_for_O0_gate"):
        assert key in rep
    assert isinstance(rep["verifier_interpreter"]["ok"], bool)


def test_llamacpp_timings_parsing_and_summary():
    resp = {"content": "x", "timings": {"prompt_n": 12, "prompt_ms": 300.0, "prompt_per_second": 40.0,
                                        "predicted_n": 64, "predicted_ms": 8000.0, "predicted_per_second": 8.0}}
    t = parse_timings(resp)
    assert t["predicted_per_second"] == 8.0
    s = summarize([dict(t, wall_ms=8400.0), dict(t, wall_ms=8600.0, predicted_per_second=9.0)])
    assert s["runs"] == 2 and s["predicted_per_second"]["median"] == 8.5


def test_cli_generators_and_npv(tmp_path, capsys):
    out = tmp_path / "ledger.jsonl"
    assert main(["gen-ledger", "--n", "8", "--seed", "1", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8 and all("answer" in r for r in rows)
    assert main(["gen-physics", "--n", "4", "--seed", "1", "--out", str(tmp_path / "p.jsonl")]) == 0
    assert main(["npv", "--answer", "total 2793.00", "--source", "tool> 2793"]) == 0
    assert main(["npv", "--answer", "total 2795", "--source", "tool> 2793"]) == 1
    assert main(["stats", "--k", "6", "--n", "6"]) == 0
    capsys.readouterr()
