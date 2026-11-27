"""Offline unit tests for laya_effort_router (zero local model or server paths required)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from laya_effort_router.ple import prepare_prompt_text


def test_prepare_prompt_text():
    # Basic string
    assert prepare_prompt_text("hello") == "hello"
    assert prepare_prompt_text(None) == ""
    assert prepare_prompt_text(12345) == "12345"

    # OpenAI messages: extracts latest user turn in O(1)
    big_sys = "x" * 200_000
    msgs = [
        {"role": "system", "content": big_sys},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    out = prepare_prompt_text(msgs)
    assert "old answer" in out and "What is the capital of France?" in out
    assert len(out) < 1000

    # Multimodal content list
    mm = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}, {"type": "text", "text": "solve 2+2"}]}]
    assert prepare_prompt_text(mm) == "solve 2+2"

    # Single dict message
    assert prepare_prompt_text({"role": "user", "content": "single"}) == "single"

    # Giant raw string: head + tail pre-slicing
    giant = "HEAD" + ("a" * 500_000) + "TAIL"
    sliced = prepare_prompt_text(giant, head_chars=64, tail_chars=64)
    assert sliced.startswith("HEAD") and sliced.endswith("TAIL")
    assert len(sliced) == 64 + len("\n...\n") + 64


if __name__ == "__main__":
    test_prepare_prompt_text()
    print("PASS: test_router_unit")
