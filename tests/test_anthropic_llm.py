"""AnthropicLLM with an injected fake SDK client: request shape and reply checks. No network."""

from types import SimpleNamespace

import pytest

from ai_news.anthropic_llm import AnthropicLLM

SCHEMA = {"type": "object", "properties": {"picks": {"type": "array"}}, "required": ["picks"]}


def fake_client(stop_reason="end_turn", texts=('{"picks": []}',)):
    """Stands in for ``anthropic.Anthropic``; records the ``messages.create`` kwargs."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = [SimpleNamespace(type="text", text=t) for t in texts]
        return SimpleNamespace(stop_reason=stop_reason, content=content)

    return SimpleNamespace(messages=SimpleNamespace(create=create), calls=calls)


def test_complete_asks_for_structured_output_on_the_configured_model_and_returns_the_text():
    client = fake_client()
    llm = AnthropicLLM(api_key="sk-test", model="claude-sonnet-5-5", client=client)

    assert llm.complete("the system", "the prompt", SCHEMA) == '{"picks": []}'

    [call] = client.calls
    assert call["model"] == "claude-sonnet-5-5"
    assert call["system"] == "the system"
    assert call["messages"] == [{"role": "user", "content": "the prompt"}]
    assert call["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_a_stop_other_than_end_turn_raises(stop_reason):
    llm = AnthropicLLM(api_key="sk-test", client=fake_client(stop_reason=stop_reason))

    with pytest.raises(RuntimeError, match=stop_reason):
        llm.complete("s", "p", SCHEMA)


def test_a_reply_with_no_text_raises():
    llm = AnthropicLLM(api_key="sk-test", client=fake_client(texts=()))

    with pytest.raises(RuntimeError, match="no text"):
        llm.complete("s", "p", SCHEMA)


def test_the_real_client_gets_a_short_timeout_so_a_cron_run_cannot_hang():
    llm = AnthropicLLM(api_key="sk-test")  # builds the SDK client; makes no call

    assert llm.client.timeout == 120
