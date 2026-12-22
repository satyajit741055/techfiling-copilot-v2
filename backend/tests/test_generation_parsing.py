import pytest
from fakes import FakeLLM

from techfiling.generation.models import LLMAnswer
from techfiling.generation.parsing import (
    ParseError,
    extract_json,
    parse_answer,
    repair_instruction,
    request_answer,
)
from techfiling.model_runtime.types import ChatMessage, LLMError

GOOD = '{"citations": ["S1"], "status": "answered", "calculation": null, "answer": "391,035"}'
BAD_SHAPE = (
    '{"citations": ["S1"], "status": "maybe", "calculation": null, "answer": "x"}'
)
MESSAGES = [
    ChatMessage(role="system", content="rules"),
    ChatMessage(role="user", content="sources + question"),
]


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        f"```json\n{GOOD}\n```",
        f"```\n{GOOD}\n```",
        f"Here is the answer:\n{GOOD}\nHope this helps.",
    ],
    ids=["plain", "json_fence", "bare_fence", "prose_around"],
)
def test_parse_accepts_json_with_common_wrappers(text):
    assert parse_answer(text) == LLMAnswer.model_validate_json(GOOD)


@pytest.mark.parametrize(
    ("text", "finish_reason", "kind"),
    [
        ("", "stop", "empty"),
        ("   \n", "refusal", "empty"),
        ('{"citations": ["S1"], "status": "answ', "length", "truncated"),
        ('{"citations": ["S1"], "status": "answ', "stop", "invalid_json"),
        ("The answer is 391,035.", "stop", "invalid_json"),
        (BAD_SHAPE, "stop", "invalid_shape"),
        (
            '{"citations": ["S1"], "status": "answered", "answer": "x"}',
            "stop",
            "invalid_shape",
        ),
    ],
    ids=[
        "empty",
        "blank_refusal",
        "truncated",
        "broken_json",
        "prose_only",
        "bad_status",
        "missing_field",
    ],
)
def test_parse_classifies_failures(text, finish_reason, kind):
    with pytest.raises(ParseError) as info:
        parse_answer(text, finish_reason)
    assert info.value.kind == kind


def test_complete_json_at_the_token_limit_still_parses():
    assert parse_answer(GOOD, finish_reason="length").citations == ["S1"]


def test_shape_error_detail_names_the_field():
    with pytest.raises(ParseError, match="status"):
        parse_answer(BAD_SHAPE)


def test_extract_json_leaves_text_without_braces_alone():
    assert extract_json("  no json here ") == "no json here"


def test_repair_instruction_lists_keys_and_problem():
    message = repair_instruction(
        ParseError("invalid_shape", "status: Input should be 'answered'")
    )
    assert "status: Input should be 'answered'" in message
    assert "citations, status, calculation, answer" in message
    assert "shorter" in repair_instruction(ParseError("truncated", "x"))


def test_first_reply_ok_means_one_call():
    llm = FakeLLM([GOOD])
    attempt = request_answer(llm, MESSAGES)
    assert attempt.answer is not None and attempt.errors == []
    assert len(attempt.responses) == len(llm.calls) == 1
    assert llm.calls[0].json_schema == LLMAnswer.model_json_schema()


def test_repair_shows_the_bad_reply_and_the_error():
    llm = FakeLLM([BAD_SHAPE, GOOD])
    attempt = request_answer(llm, MESSAGES)
    assert attempt.answer is not None
    assert [e.kind for e in attempt.errors] == ["invalid_shape"]
    assert len(attempt.responses) == 2
    retry = llm.calls[1].messages
    assert retry[:2] == MESSAGES
    assert (retry[2].role, retry[2].content) == ("assistant", BAD_SHAPE)
    assert retry[3].role == "user" and "status" in retry[3].content


def test_gives_up_after_one_repair():
    attempt = request_answer(FakeLLM(["nope", "still nope"]), MESSAGES)
    assert attempt.answer is None
    assert [e.kind for e in attempt.errors] == ["invalid_json", "invalid_json"]
    assert len(attempt.responses) == 2


def test_no_repairs_means_one_call():
    attempt = request_answer(FakeLLM(["nope"]), MESSAGES, max_repairs=0)
    assert attempt.answer is None and len(attempt.responses) == 1


def test_backend_errors_propagate():
    with pytest.raises(LLMError):
        request_answer(FakeLLM([LLMError("down")]), MESSAGES)


def test_null_answer_on_a_refusal_is_a_refusal():
    text = '{"citations": [], "status": "insufficient_context", "calculation": null, "answer": null}'
    parsed = parse_answer(text)
    assert parsed.status == "insufficient_context" and parsed.answer == ""


def test_null_answer_on_an_answer_is_still_a_shape_error():
    text = '{"citations": ["S1"], "status": "answered", "calculation": null, "answer": null}'
    with pytest.raises(ParseError) as info:
        parse_answer(text)
    assert info.value.kind == "invalid_shape"
