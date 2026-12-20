"""Send one prompt to the configured LLM and print the response with tokens and latency.

uv run python -m techfiling.model_runtime.llm_cli "Say OK"
uv run python -m techfiling.model_runtime.llm_cli "Say OK" --provider ollama --model llama3.2
"""

import argparse
import sys
from typing import get_args

from techfiling.core.config import LLMProvider

from .factory import create_llm
from .types import ChatMessage, LLMError


def main() -> None:
    parser = argparse.ArgumentParser(description="One call to the configured LLM")
    parser.add_argument("prompt", help="the user message, in quotes")
    parser.add_argument("--system", help="optional system message")
    parser.add_argument("--provider", choices=get_args(LLMProvider))
    parser.add_argument("--model", help="override LLM_MODEL")
    args = parser.parse_args()

    llm = create_llm(args.model, provider=args.provider)
    messages = [ChatMessage(role="user", content=args.prompt)]
    if args.system:
        messages.insert(0, ChatMessage(role="system", content=args.system))
    try:
        response = llm.complete(messages)
    except LLMError as e:
        sys.exit(f"error: {e}")
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
