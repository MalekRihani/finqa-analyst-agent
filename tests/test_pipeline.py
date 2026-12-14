"""Offline tests: calculator, retriever and the full agent loop with a scripted (fake) LLM."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from calculator import run_program, parse_number, is_correct
from report import load
from agent import ask


class ScriptedLLM(FakeMessagesListChatModel):
    """Plays back fixed messages and accepts bind_tools, so the LangGraph loop runs offline."""
    def bind_tools(self, tools, **kw):
        return self


def test_parse_number():
    assert parse_number("$ 1,234.5") == 1234.5
    assert parse_number("( 12 )") == -12
    assert abs(parse_number("25%") - 0.25) < 1e-12
    assert parse_number("$ -61.1 ( 61.1 )") == -61.1


def test_calculator_steps():
    assert abs(run_program("subtract(153.7, 139.9), divide(#0, 139.9)") - 0.09864) < 1e-4
    assert run_program("greater(5, 3)") == "yes"


def test_agent_loop_end_to_end():
    r = load("test")[2]  # ADI 2011: % change in cash flow hedges
    script = [
        AIMessage(content="", tool_calls=[{"name": "search_report", "args": {"query": "cash flow hedges 2011 2010"}, "id": "1"}]),
        AIMessage(content="", tool_calls=[{"name": "calculate", "args": {"program": "subtract(153.7, 139.9), divide(#0, 139.9)"}, "id": "2"}]),
        AIMessage(content="EVIDENCE: text_22\nPROGRAM: subtract(153.7, 139.9), divide(#0, 139.9)\nANSWER: 0.0986"),
    ]
    res = ask(r, llm=ScriptedLLM(responses=script))
    assert [c["name"] for c in res["tool_calls"]] == ["search_report", "calculate"]
    assert res["evidence"] == "text_22"
    assert is_correct(parse_number(res["answer"]), r.answer)
