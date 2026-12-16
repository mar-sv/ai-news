"""ClaudeCliLLM with an injected fake runner: command shape, billing isolation, reply checks."""

import json
import subprocess

import pytest

from ai_news.claude_cli_llm import ClaudeCliLLM

SCHEMA = {"type": "object", "properties": {"picks": {"type": "array"}}, "required": ["picks"]}


def fake_runner(stdout=None, returncode=0, stderr=""):
    calls = []
    if stdout is None:
        stdout = json.dumps(
            {"type": "result", "subtype": "success", "is_error": False, "structured_output": {"picks": []}}
        )

    def run(args, **kwargs):
        calls.append({"args": args, **kwargs})
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr=stderr)

    run.calls = calls  # type: ignore[attr-defined]
    return run


def flag(args, name):
    return args[args.index(name) + 1]


def test_runs_one_isolated_headless_call_with_the_schema_and_returns_structured_output_as_json():
    runner = fake_runner()
    llm = ClaudeCliLLM(command="/usr/bin/claude", model="claude-sonnet-5-5", runner=runner)

    assert json.loads(llm.complete("the system", "the prompt", SCHEMA)) == {"picks": []}

    [call] = runner.calls
    args = call["args"]
    assert args[:2] == ["/usr/bin/claude", "-p"]
    assert flag(args, "--output-format") == "json"
    assert json.loads(flag(args, "--json-schema")) == SCHEMA
    assert flag(args, "--system-prompt") == "the system"
    assert flag(args, "--model") == "claude-sonnet-5-5"
    assert flag(args, "--tools") == ""
    assert {"--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert call["input"] == "the prompt"
    assert call["timeout"] > 0


def test_api_key_is_never_passed_on_and_the_oauth_token_is(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-would-bill-the-api")
    runner = fake_runner()

    ClaudeCliLLM(oauth_token="oauth-from-dotenv", runner=runner).complete("s", "p", SCHEMA)

    env = runner.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-from-dotenv"


def test_falls_back_to_the_result_text_when_there_is_no_structured_output():
    stdout = json.dumps({"subtype": "success", "is_error": False, "result": '{"picks": []}'})

    assert ClaudeCliLLM(runner=fake_runner(stdout=stdout)).complete("s", "p", SCHEMA) == '{"picks": []}'


@pytest.mark.parametrize(
    "runner, match",
    [
        (fake_runner(returncode=1, stderr="Not logged in"), "Not logged in"),
        (fake_runner(stdout=json.dumps({"subtype": "error_max_turns", "is_error": True, "result": "x"})), "error"),
        (fake_runner(stdout=json.dumps({"subtype": "success", "is_error": False, "result": ""})), "no structured"),
    ],
)
def test_failures_raise_so_the_pipeline_falls_back(runner, match):
    with pytest.raises(RuntimeError, match=match):
        ClaudeCliLLM(runner=runner).complete("s", "p", SCHEMA)
