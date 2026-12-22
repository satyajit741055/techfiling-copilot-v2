import hashlib
from datetime import date

import pytest

from techfiling.generation.context import build_context
from techfiling.generation.models import LLMAnswer
from techfiling.generation.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPTS,
    build_messages,
    system_prompt,
)
from techfiling.retrieval.models import RetrievedChunk

# Rendered prompts that have eval results. Editing one of them (or an LLMAnswer field
# description, which is part of the prompt) fails this test: add a new version instead.
FROZEN = {"v1": "4ac0496164342a53", "v2": "0147409cc95159a5", "v3": "86e7966e3c0a0f7c"}

CHUNK = RetrievedChunk(
    chunk_id="AAPL_10-K_2024_c0001",
    doc_id="AAPL_10-K_2024",
    ticker="AAPL",
    fiscal_year=2024,
    period_end=date(2024, 9, 28),
    section="Item 8",
    section_title="Financial Statements",
    type="text",
    breadcrumb="AAPL 10-K 2024 > Part II > Item 8 > Financial Statements",
    text="Net sales were 391,035 (in millions).",
    element_orders=[1],
    score=1.0,
    rank=1,
)


@pytest.mark.parametrize("version", sorted(FROZEN))
def test_frozen_prompts_are_unchanged(version):
    digest = hashlib.sha256(system_prompt(version).encode()).hexdigest()[:16]
    assert digest == FROZEN[version], (
        f"prompt {version} changed; add a new version instead"
    )


def test_current_version_exists():
    assert PROMPT_VERSION in SYSTEM_PROMPTS


def test_field_list_matches_the_contract_in_order():
    prompt = system_prompt()
    positions = [prompt.index(f"- {name}: ") for name in LLMAnswer.model_fields]
    assert positions == sorted(positions)
    assert "{fields}" not in prompt


def test_messages_put_instructions_in_system_and_question_last():
    context = build_context([CHUNK])
    system, user = build_messages("What were net sales?", context)
    assert (system.role, user.role) == ("system", "user")
    assert "<source id=" not in system.content
    assert user.content.startswith(context.text)
    assert user.content.endswith("Question: What were net sales?")


def test_unknown_version_raises():
    with pytest.raises(ValueError, match="Unknown prompt version"):
        system_prompt("v999")
