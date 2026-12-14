"""Load FinQA earnings-report examples and turn each report into searchable evidence units.

Each FinQA example is one page of a real S&P 500 annual report (10-K): text before the
table, a financial table, and text after it. We split it into evidence units with the same
ids FinQA uses for its gold annotations:
  - text_i  : the i-th sentence of pre_text + post_text
  - table_i : row i of the table, written out as sentences ("the 2015 of net revenue is $ 5829 ;")
"""
import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Report:
    uid: str
    filename: str          # e.g. "ETR/2016/page_23.pdf" (ticker / year / page)
    question: str
    program: str           # gold reasoning program, e.g. "subtract(5829, 5735)"
    answer: float          # gold executed answer
    gold_ids: list         # ids of the gold evidence units
    units: dict            # id -> evidence text
    table: list            # raw table rows


def table_row_to_text(header, row):
    """Linearise one table row the same way FinQA annotators did."""
    name = row[0]
    parts = []
    for col, cell in zip(header[1:], row[1:]):
        if str(cell).strip():
            parts.append(f"the {col} of {name} is {cell} ;")
    return " ".join(parts) if parts else name


def build_units(ex):
    units = {}
    sentences = ex["pre_text"] + ex["post_text"]
    for i, s in enumerate(sentences):
        if s.strip() and s.strip() != ".":
            units[f"text_{i}"] = s
    table = ex["table"]
    header = table[0] if table else []
    for i, row in enumerate(table):
        if i == 0:
            continue
        units[f"table_{i}"] = table_row_to_text(header, row)
    return units


def load(split="test"):
    raw = json.load(open(DATA / f"{split}.json"))
    out = []
    for ex in raw:
        qa = ex["qa"]
        out.append(Report(
            uid=ex["id"], filename=ex["filename"], question=qa["question"],
            program=qa["program"], answer=qa["exe_ans"],
            gold_ids=list(qa["gold_inds"].keys()), units=build_units(ex), table=ex["table"],
        ))
    return out
