# FinQA Analyst Agent 🤖📈

An **LLM agent that answers numerical questions about real company annual reports (10-K)**: it searches the report, reads the financial table, computes the answer with a safe calculator, and **cites the evidence it used**.

Built and evaluated on **[FinQA](https://github.com/czyssrs/FinQA)** (Chen et al., EMNLP 2021): 8,281 expert-written questions over earnings reports of S&P 500 companies, each with the gold evidence and the gold calculation.

> **Q (Analog Devices, 10-K 2011):** *What is the percentage change in cash flow hedges in 2011 compared to 2010?*
> → `search_report` finds `[text_22]` "… $ 153.7 million and $ 139.9 million, respectively, of cash flow hedges …"
> → `calculate("subtract(153.7, 139.9), divide(#0, 139.9)")` → **0.0986 (+9.9%)** ✅ matches the gold answer

**Stack:** Python · LangGraph (ReAct agent) · LangChain tools · any tool-calling LLM (Llama 3.1 via Ollama, or GPT) · BM25 + TF-IDF hybrid retrieval · FastAPI · pytest

## Why this design
Most errors of LLMs on financial questions are not "reasoning" errors. They are **finding the wrong number** or **doing arithmetic in their head**. So the agent is built to remove both:

| Tool | What it does | Why |
|---|---|---|
| `search_report(query, k)` | Hybrid retrieval over the report's sentences **and table rows**, returns evidence ids | The model must ground every number in a cited source |
| `read_table()` | Full financial table | Many answers combine rows / years |
| `calculate(program)` | Executes step programs like `subtract(5829, 5735), divide(#0, 5735)` (no `eval`) | No mental arithmetic; errors are returned so the model can fix its program |

The agent must end with `EVIDENCE / PROGRAM / ANSWER`, so every answer is **auditable**.

## Results (measured, FinQA test set, 1,147 questions)

**1. The calculator is exact.** Running the gold program of every question through the agent's calculator reproduces **1,147 / 1,147** gold answers (and 883 / 883 on dev), including table operations, percentages, negative numbers in parentheses and `$ -61.1 ( 61.1 )` style cells → `python check_calculator.py`

**2. Retrieval is the bottleneck, and the hybrid search fixes a good part of it.**
A question counts as *answerable* at k only if **all** of its gold evidence units are in the top-k results (a report page has ~28 units on average).

| Search method | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| BM25 | 31.6% | 59.5% | 70.2% | 81.9% |
| TF-IDF | 35.1% | 61.9% | 73.0% | 84.7% |
| **Hybrid (ours)** | **38.2%** | **67.2%** | **77.4%** | **88.4%** |

Hybrid = BM25 + TF-IDF + a boost for table rows and for units mentioning the years in the question. The two boost values were **tuned on dev only**, then reported on test. Gain over TF-IDF at k=5: **+4.4 points, 95% CI [+2.5, +6.4]** (paired bootstrap, 10,000 resamples; 93 questions won vs 42 lost) → `python significance.py`

![retrieval recall](figures/retrieval_recall.png)

**3. Where it still fails** (hybrid, k=5) → `python analyze.py`

| Question needs… | n | all evidence found |
|---|---|---|
| 1 fact | 568 | 94.0% |
| 2+ facts | 579 | 61.1% |
| table rows only | 706 | 89.8% |
| text only | 283 | 72.1% |
| **table + text** | 158 | **31.6%** |

Multi-hop questions that mix the table with a sentence are the hard case. This is why the agent is allowed to call `search_report` several times with different queries and to `read_table()` directly, instead of a single retrieve-then-answer step.

**4. End-to-end agent accuracy** depends on the LLM you plug in, so it is measured with `evaluate_agent.py` (execution accuracy within 1%, FinQA convention, plus the rate of answers citing all gold evidence). No end-to-end number is reported here until it has been run.

## Run it
```bash
pip install -r requirements.txt
python download_data.py                  # FinQA train/dev/test (~100 MB)
python check_calculator.py               # tool sanity check
python evaluate_retrieval.py             # retrieval table above (tunes on dev, reports test)
python -m pytest -q tests                # includes a full agent loop with a scripted LLM (offline)

ollama pull llama3.1                     # or set LLM_BASE_URL / LLM_MODEL / LLM_API_KEY for GPT
python src/agent.py 2                    # ask test question #2
python evaluate_agent.py --n 200         # end-to-end accuracy
uvicorn app:app --reload                 # GET /reports, POST /ask {"report_id": ..., "question": ...}
```

## Project structure
```
src/report.py       FinQA loader: report page -> evidence units with FinQA's gold ids
src/retriever.py    BM25 / TF-IDF / hybrid search over one report
src/calculator.py   safe step-program executor + FinQA answer matching
src/tools.py        LangChain tools bound to one report
src/agent.py        LangGraph ReAct agent + system prompt
evaluate_*.py       measured results; analyze.py / significance.py figures and stats
tests/              offline tests (incl. scripted-LLM agent loop)
```

## Limitations
- One report page per question (FinQA setting); a full 10-K would need a first stage that finds the right page.
- Retrieval is lexical; a dense / cross-encoder re-ranker is the next step, especially for table + text questions.

Data: FinQA, Chen et al., *FinQA: A Dataset of Numerical Reasoning over Financial Data*, EMNLP 2021 (MIT license).
