from types import SimpleNamespace

from chaosbench.harness.models import OPENROUTER_IGNORE, OPENROUTER_ONLY, ChatModel


def fake_response(provider=None):
    msg = SimpleNamespace(content="done", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2), provider=provider)


def capture(model, response):
    sent = {}

    def create(**kw):
        sent.update(kw)
        return response

    model._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return sent


def test_openrouter_skips_hosts_that_drop_tool_arguments(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    m = ChatModel("openrouter:openai/gpt-oss-120b")
    sent = capture(m, fake_response("BaseTen"))
    reply = m.complete([{"role": "user", "content": "hi"}], [])
    assert sent["extra_body"] == {"provider": {"only": OPENROUTER_ONLY["openai/gpt-oss-120b"], "allow_fallbacks": False}}
    assert not set(OPENROUTER_IGNORE) & {h for hosts in OPENROUTER_ONLY.values() for h in hosts}
    assert reply.served_by == "BaseTen"


def test_unchecked_openrouter_models_still_skip_known_bad_hosts(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    m = ChatModel("openrouter:qwen/qwen3-32b")
    sent = capture(m, fake_response())
    m.complete([{"role": "user", "content": "hi"}], [])
    assert sent["extra_body"] == {"provider": {"ignore": OPENROUTER_IGNORE}}


def test_ollama_keeps_its_own_settings():
    m = ChatModel("ollama:qwen3:8b")
    sent = capture(m, fake_response())
    reply = m.complete([{"role": "user", "content": "hi"}], [])
    assert sent["extra_body"] == {"reasoning_effort": "none"}
    assert reply.served_by is None
