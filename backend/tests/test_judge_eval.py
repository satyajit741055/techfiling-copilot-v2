import sys

from judge_eval import (
    agreement,
    end_to_end_correct,
    llm_test_case_fields,
    read_env_key,
    select_cases,
    summarize,
)


def case(
    rid: str,
    variant: str = "pipeline",
    *,
    answered: bool = True,
    should_answer: bool = True,
    values: bool = False,
    numeric_correct: bool | None = None,
) -> dict:
    return {
        "id": rid,
        "variant": variant,
        "category": "exact_numeric",
        "question": f"Question {rid}?",
        "expected_answer": "Expected.",
        "expected_values": [{"label": "x"}] if values else [],
        "should_answer": should_answer,
        "context": [{"text": "chunk one"}, {"text": "chunk two"}],
        "result": {
            "status": "answered" if answered else "refused",
            "answer": "Answer.",
        },
        "scores": {"numeric_correct": numeric_correct},
    }


def judged(c: dict, correctness: float | None, faithfulness: float = 1.0) -> dict:
    return {
        "id": c["id"],
        "variant": c["variant"],
        "numeric_correct": c["scores"]["numeric_correct"],
        "judge": {
            "faithfulness": {"score": faithfulness},
            "correctness": {"score": correctness},
        },
    }


def test_judge_needs_no_deepeval_in_the_project_env():
    assert "deepeval" not in sys.modules  # importing the module must not pull it in


def test_select_cases_takes_answered_answerable_cases_by_default():
    cases = [
        case("a"),
        case("b", answered=False),
        case("c", "no_gold", should_answer=False),
    ]
    assert [c["id"] for c in select_cases(cases)] == ["a"]
    assert [c["id"] for c in select_cases(cases, include_unanswerable=True)] == [
        "a",
        "c",
    ]
    assert select_cases(cases, ids=["zzz"]) == []


def test_test_case_uses_the_scored_answer_and_every_chunk_seen():
    fields = llm_test_case_fields(case("a"))
    assert fields["actual_output"] == "Answer."
    assert fields["retrieval_context"] == ["chunk one", "chunk two"]


def test_end_to_end_uses_code_for_numeric_and_judge_for_narrative():
    numeric = case("n", values=True, numeric_correct=False)
    assert (
        end_to_end_correct(numeric, judged(numeric, 0.9)) is False
    )  # code wins on numbers
    narrative = case("t")
    assert end_to_end_correct(narrative, judged(narrative, 0.8)) is True
    assert end_to_end_correct(narrative, judged(narrative, 0.5)) is False
    assert end_to_end_correct(narrative, None) is None  # not judged yet
    assert (
        end_to_end_correct(case("r", answered=False), None) is False
    )  # refusal = wrong


def test_agreement_counts_judge_vs_code_on_numeric_questions():
    ok = case("a", values=True, numeric_correct=True)
    wrong = case("b", values=True, numeric_correct=False)
    result = agreement([judged(ok, 0.9), judged(wrong, 0.9)])
    assert result["agreement"] == {"value": 0.5, "n": 2}
    assert result["code_wrong__judge_ok"] == 1  # the judge missed a wrong number


def test_summary_reports_n_and_unjudged_cases():
    a, b = case("a"), case("b")
    summary = summarize([a, b], [judged(a, 0.8, faithfulness=0.5)])
    assert summary["overall"]["faithfulness"]["mean"] == {"value": 0.5, "n": 1}
    assert summary["overall"]["correctness"]["pass_rate"] == {"value": 1.0, "n": 1}
    assert summary["end_to_end_correct"]["pipeline"] == {
        "value": 1.0,
        "n": 1,
        "not_judged": 1,
    }


def test_read_env_key_prefers_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nOPENAI_API_KEY='from-file'\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert read_env_key("OPENAI_API_KEY", env) == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert read_env_key("OPENAI_API_KEY", env) == "from-env"
    assert read_env_key("MISSING", env) is None
