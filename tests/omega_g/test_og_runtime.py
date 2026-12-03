import json

from omega_g import ledger_tasks, physics_tasks, runtime
from omega_g.runtime import ToolRegistry, normalize_npv, npv_check, parse_call, run_task


def test_npv_normalizes_commas_zeros_dates_and_list_markers():
    assert normalize_npv("1. First item 2026-12-03") == "First item "
    assert npv_check("Total 1,500.00", ["tool> 1500"])["ok"] is True
    bad = npv_check("Total 1,777.00", ["tool> 1500"])
    assert bad["ok"] is False and any("1,777" in x for x in bad["unsupported"])


def test_parse_call_accepts_only_known_tools():
    ok = parse_call('{"tool":"ledger","question":"q","answer":""}')
    assert ok and ok.tool == "ledger" and ok.question == "q"
    assert parse_call('{"tool":"unknown","question":"q"}') is None
    assert parse_call("not json") is None


def test_tool_registry_returns_generator_computed_answers():
    led = ledger_tasks.generate(2, seed=1, langs=("en",))
    phy = physics_tasks.generate(2, seed=1, langs=("en",))
    reg = ToolRegistry.from_tasks(led, phy)
    for t in led:
        v, ok = reg.call(runtime.ToolCall("ledger", t.question))
        assert ok and v == t.answer
    for t in phy:
        v, ok = reg.call(runtime.ToolCall("physics", t.question))
        assert ok and v.startswith(str(t.answer))


def test_run_task_with_a_forced_tool_call_is_scored(monkeypatch):
    t = ledger_tasks.generate(1, seed=1, langs=("en",))[0]
    reg = ToolRegistry.from_tasks([t], [])
    monkeypatch.setattr(runtime, "chat_tool",
                        lambda *a, **k: json.dumps({"tool": "ledger", "question": t.question, "answer": ""}))
    r = run_task("http://unused", t, "ledger", reg, verify=False)
    assert r["correct"] is True and r["tool_call_ok"] is True and r["tool_ok"] is True
