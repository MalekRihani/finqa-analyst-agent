"""Sanity check of the agent's calculator: run every gold FinQA program and compare to the gold answer."""
import sys
sys.path.insert(0, "src")
from report import load
from calculator import run_program, is_correct

for split in ["dev", "test"]:
    data = load(split)
    ok, errs = 0, []
    for r in data:
        try:
            ok += is_correct(run_program(r.program, r.table), r.answer)
        except Exception as e:
            errs.append((r.uid, r.program, str(e)))
    print(f"{split}: calculator reproduces {ok}/{len(data)} gold answers ({ok/len(data):.1%}); errors={len(errs)}")
    for e in errs[:5]:
        print("  ", e)
