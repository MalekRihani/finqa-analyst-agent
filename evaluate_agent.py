"""Evaluate the agent end-to-end on FinQA test questions (needs an LLM, e.g. Ollama or GPT).

Reports execution accuracy (answer within 1% of gold, FinQA convention), how often the agent
cited all gold evidence, and how many tool calls it used.
    python evaluate_agent.py --n 200
"""
import argparse, json, sys, time
sys.path.insert(0, "src")
from report import load
from calculator import parse_number, is_correct
from agent import ask

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", default="results/agent_eval.jsonl")
args = ap.parse_args()

data = load("test")[: args.n]
correct = cited = 0
with open(args.out, "w") as f:
    for i, r in enumerate(data, 1):
        t0 = time.time()
        try:
            res = ask(r)
            ans = res["answer"]
            pred = ans if ans.lower() in ("yes", "no") else parse_number(ans)
            ok = is_correct(pred, r.answer)
            ev = {e.strip() for e in res["evidence"].split(",") if e.strip()}
            full = set(r.gold_ids) <= ev
        except Exception as e:
            res, ok, full = {"text": f"ERROR {e}", "tool_calls": []}, False, False
        correct += ok
        cited += full
        f.write(json.dumps({"id": r.uid, "question": r.question, "gold": r.answer, "correct": bool(ok),
                            "cited_all_gold": bool(full), "n_tool_calls": len(res["tool_calls"]),
                            "seconds": round(time.time() - t0, 1), "output": res["text"]}) + "\n")
        print(f"[{i}/{len(data)}] acc={correct/i:.3f} evidence={cited/i:.3f}", end="\r")
print(f"\nexecution accuracy: {correct/len(data):.3f} | cited all gold evidence: {cited/len(data):.3f}")
