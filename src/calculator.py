"""A small, safe calculator for financial reasoning.

The agent never runs Python `eval`. It writes a program in FinQA's step language, e.g.
    subtract(5829, 5735), divide(#0, 5735)
where #k refers to the result of step k. Supported operations cover all programs in FinQA.
"""
import re

OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
    "exp": lambda a, b: a ** b,
    "greater": lambda a, b: "yes" if a > b else "no",
}
TABLE_OPS = {"table_sum": sum, "table_average": lambda v: sum(v) / len(v),
             "table_max": max, "table_min": min}
STEP = re.compile(r"([a-z_]+)\(([^()]*)\)")


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def parse_number(tok):
    """Turn report-style numbers into floats.

    '$ 1,234.5' -> 1234.5, '( 12 )' -> -12, '25%' -> 0.25 (percentages become fractions,
    as in FinQA), '$ -61.1 ( 61.1 )' -> -61.1 (first number wins), 'const_100' -> 100, 'const_m1' -> -1.
    """
    t = str(tok).strip().lower()
    if t.startswith("const_"):
        c = t[6:]
        return -1.0 if c == "m1" else float(c)
    m = NUM.search(t)
    if not m:
        raise ValueError(f"not a number: {tok}")
    v = float(m.group(0).replace(",", ""))
    if t.startswith("(") and t.endswith(")") and len(NUM.findall(t)) == 1:
        v = -abs(v)
    if t[m.end():].lstrip().startswith("%"):
        v /= 100
    return v


def table_row_values(table, row_name):
    """Numbers of the table row whose name matches `row_name` (used by table_* ops)."""
    key = row_name.strip().lower()
    for row in table[1:]:
        if row[0].strip().lower() == key:
            vals = []
            for cell in row[1:]:
                try:
                    vals.append(parse_number(cell))
                except ValueError:
                    pass
            return vals
    raise ValueError(f"row not found: {row_name}")


def run_program(program, table=None):
    """Execute a FinQA-style program; returns the last step's result."""
    results = []
    steps = STEP.findall(program)
    if not steps:
        raise ValueError("no operation found")
    for op, args in steps:
        if op in TABLE_OPS:
            if table is None:
                raise ValueError(f"{op} needs the report table")
            row = args.split(",")[0]
            results.append(TABLE_OPS[op](table_row_values(table, row)))
            continue
        if op not in OPS:
            raise ValueError(f"unknown operation: {op}")
        a, b = [s.strip() for s in args.split(",")][:2]
        vals = [results[int(x[1:])] if x.startswith("#") else parse_number(x) for x in (a, b)]
        results.append(OPS[op](*vals))
    return results[-1]


def is_correct(pred, gold, rel_tol=0.01):
    """FinQA-style check: yes/no must match; numbers within 1% (also accepts % vs fraction)."""
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred).strip().lower() == str(gold).strip().lower()
    for p in (pred, pred / 100, pred * 100):
        if abs(p - gold) <= rel_tol * max(abs(gold), 1e-9) or abs(p - gold) < 1e-5:
            return True
    return False
