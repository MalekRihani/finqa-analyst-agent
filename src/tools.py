"""Tools the LLM can call. Each set of tools is bound to one annual-report page."""
from langchain_core.tools import tool
from calculator import run_program
from retriever import Retriever


def make_tools(report, retriever=None):
    retriever = retriever or Retriever()

    @tool
    def search_report(query: str, k: int = 5) -> str:
        """Search this annual report for the sentences or table rows relevant to `query`.
        Returns evidence ids (text_i / table_i) with their content."""
        hits = retriever.search(query, report.units, k=min(max(k, 1), 10))
        return "\n".join(f"[{uid}] {text}" for uid, text, _ in hits)

    @tool
    def read_table() -> str:
        """Return the full financial table of this report page, one row per line."""
        return "\n".join(" | ".join(str(c) for c in row) for row in report.table)

    @tool
    def calculate(program: str) -> str:
        """Run a calculation. Write steps like: subtract(5829, 5735), divide(#0, 5735)
        Operations: add, subtract, multiply, divide, exp, greater, table_sum(row name),
        table_average(row name), table_max(row name), table_min(row name).
        #k is the result of step k. Percentages like 25% are read as 0.25."""
        try:
            return str(run_program(program, report.table))
        except Exception as e:  # the model sees the error and can fix its program
            return f"ERROR: {e}"

    return [search_report, read_table, calculate]
