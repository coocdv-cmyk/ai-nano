from omega_g.research_qa_bench import generate, verify


def test_research_qa_triangulation_verdicts():
    items = generate(6, seed=1_000_003)
    reports = [verify(i) for i in items]
    assert [r["ok"] for r in reports] == [True] * 6
    assert {i.expected_status for i in items} == {"confirmed", "conflict", "insufficient"}
    by_status = {i.expected_status: verify(i) for i in items}
    assert by_status["confirmed"]["answerable"] is True
    assert by_status["conflict"]["abstained"] is True
    assert by_status["insufficient"]["abstained"] is True
