"""Send a prompt to a language model and get its answer back as text."""

from typing import Any, Protocol


class LLM(Protocol):
    """Something that answers a prompt with text."""

    def complete(self, prompt: str) -> str: ...


class AnthropicLLM:
    """LLM backed by the Anthropic Messages API. The anthropic package is imported
    and the client created on first use, so it is only required when this class is
    actually used. The client reads the API key from the environment."""

    def __init__(
        self,
        model_name: str = "claude-sonnet-5-6",
        max_tokens: int = 4096,
        client: Any | None = None,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._client = client

    def complete(self, prompt: str) -> str:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        message = self._client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")
