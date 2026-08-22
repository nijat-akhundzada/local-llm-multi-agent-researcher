"""LLM chains used to write and review the research report."""

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

load_dotenv()


def build_llm(*, stop: list[str] | None = None) -> ChatOllama:
    """Create the local chat model from environment configuration."""
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "gemma4:e2b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
        reasoning=False,
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "4096")),
        stop=stop,
    )


def extract_response(message: AIMessage) -> str:
    """Return model text and reject empty or token-limited responses."""
    text = message.text.strip()
    if not text:
        raise ValueError(
            "Ollama returned an empty response. Check that OLLAMA_MODEL supports "
            "chat generation and try the request again."
        )
    if message.response_metadata.get("done_reason") == "length":
        raise ValueError(
            "Ollama stopped because it reached OLLAMA_NUM_PREDICT. Increase that "
            "value in .env or request fewer sources."
        )
    return text


def build_writer_chain(llm: ChatOllama | None = None):
    # A single prompt is compatible with local models that do not reliably
    # distinguish separate system and user messages.
    prompt = ChatPromptTemplate.from_template(
        """Write a factual Markdown research report using only the source material below.
Topic: {topic}
Source material: {research}
Include Introduction, Key Findings, Limitations, Conclusion, and Sources.
Cite claims with the exact provided URLs. Never invent facts, quotations, or URLs.
Write 500-700 words. Do not ask for more evidence; write the report now and
identify any evidence gaps. Finish with the exact marker [END_REPORT]."""
    )
    return (
        prompt
        | (llm or build_llm(stop=["[END_REPORT]"]))
        | RunnableLambda(extract_response)
    )


def build_critic_chain(llm: ChatOllama | None = None):
    prompt = ChatPromptTemplate.from_template(
        """Review the report below against the supplied source material. Check whether
claims are supported, citations use exact source URLs, and the report is balanced and clear.
Source material: {research}
Report: {report}
Do not ask for the report; it is provided above. Respond exactly as:
Score: X/10

Strengths:
- ...

Areas to improve:
- ...

Verdict: ...
Keep the entire review under 300 words and finish with [END_REVIEW]."""
    )
    return (
        prompt
        | (llm or build_llm(stop=["[END_REVIEW]"]))
        | RunnableLambda(extract_response)
    )
