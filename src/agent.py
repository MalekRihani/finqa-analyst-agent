"""Financial analyst agent: answers numerical questions about a company's annual report.

The model never does arithmetic in its head: it must find the numbers with `search_report`
/ `read_table`, compute with `calculate`, and cite the evidence ids it used.
"""
import os
import re
import sys
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools import make_tools

SYSTEM_PROMPT = """You are a careful financial analyst. You answer questions about ONE page of a
company's annual report (10-K).
Rules:
1. Always look up the numbers with search_report or read_table. Never invent numbers.
2. Always compute with the calculate tool, even for simple arithmetic.
3. Percentage changes are fractions: (new - old) / old, e.g. 0.098 means 9.8%.
4. Finish with exactly three lines:
EVIDENCE: <comma-separated evidence ids you used>
PROGRAM: <the calculate program you used>
ANSWER: <the number, or yes/no>"""


def get_llm():
    """Any OpenAI-compatible model with tool calling: Llama 3.1 via Ollama (default) or GPT."""
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "llama3.1"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
        temperature=0,
    )


def build_agent(report, llm=None):
    return create_react_agent(llm or get_llm(), make_tools(report), prompt=SYSTEM_PROMPT)


def parse_final(text):
    out = {}
    for key in ["EVIDENCE", "PROGRAM", "ANSWER"]:
        m = re.search(rf"{key}:\s*(.+)", text)
        out[key.lower()] = m.group(1).strip() if m else ""
    return out


def ask(report, question=None, llm=None):
    agent = build_agent(report, llm)
    q = question or report.question
    state = agent.invoke({"messages": [("user", f"Report: {report.filename}\nQuestion: {q}")]},
                         {"recursion_limit": 20})
    final = state["messages"][-1].content
    calls = [c for m in state["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    return {"text": final, "tool_calls": calls, **parse_final(final)}


if __name__ == "__main__":
    from report import load
    data = load("test")
    r = data[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
    res = ask(r)
    print(f"{r.filename}\nQ: {r.question}\n\n{res['text']}\n\ngold answer: {r.answer}  gold program: {r.program}")
