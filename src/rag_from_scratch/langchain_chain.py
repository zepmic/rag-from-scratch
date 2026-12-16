"""Retrieve, prompt and answer as one LangChain expression (LCEL)."""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer only from the context below. If the answer is not there, "
            'say "not in the documents".\n\nContext:\n{context}',
        ),
        ("human", "{question}"),
    ]
)


def format_context(documents: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in documents)


def build_chain(retriever: BaseRetriever, model: BaseChatModel) -> Runnable:
    """A chain that takes a question string and returns the model's answer as a string."""
    inputs = {"context": retriever | format_context, "question": RunnablePassthrough()}
    return inputs | PROMPT | model | StrOutputParser()


def anthropic_model(name: str = "claude-sonnet-5-5", **kwargs) -> BaseChatModel:
    """A ChatAnthropic model, imported lazily so langchain-anthropic stays optional."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=name, **kwargs)
