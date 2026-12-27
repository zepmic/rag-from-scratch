import sys
from types import SimpleNamespace

from rag_from_scratch.llm import AnthropicLLM


class FakeClient:
    """Stands in for anthropic.Anthropic: records each request and returns fixed blocks."""

    def __init__(self, *blocks: SimpleNamespace):
        self.requests = []
        self._blocks = list(blocks)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(content=self._blocks)


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def test_anthropic_llm_sends_the_prompt_as_one_user_message():
    client = FakeClient(_text("green"))

    answer = AnthropicLLM(model_name="small-model", max_tokens=50, client=client).complete(
        "What color is the door?"
    )

    assert answer == "green"
    assert client.requests == [
        {
            "model": "small-model",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "What color is the door?"}],
        }
    ]


def test_anthropic_llm_joins_text_blocks_and_skips_others():
    client = FakeClient(SimpleNamespace(type="thinking"), _text("a green "), _text("door"))

    assert AnthropicLLM(client=client).complete("door?") == "a green door"


def test_anthropic_llm_creates_the_client_once_on_first_use(monkeypatch):
    created = []

    def create_client():
        created.append(FakeClient(_text("ok")))
        return created[-1]

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=create_client))
    llm = AnthropicLLM()
    assert created == []

    llm.complete("one")
    llm.complete("two")

    assert len(created) == 1
    assert len(created[0].requests) == 2
