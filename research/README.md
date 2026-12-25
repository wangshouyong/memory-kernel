# What we tried, what failed, and why

[中文研究导航](README.zh-CN.md) · [Home](../README.md) · [Evaluation protocol](../docs/EVAL-PROTOCOL.md) · [Historical report](../docs/EVAL-REPORT-2026-12-11.md)

[LoCoMo and LongMemEval-S end-to-end evaluation (December 25, 2026)](../docs/BENCHMARK-E2E-20261225.md) — full coverage, category scores, and scoring limitations (report in Chinese).

We want to recover the original evidence and use it in the right context. The links below lead to detailed research notes in Chinese. This guide summarizes the comparisons behind the product decisions.

| Question | What changed the decision | Product choice |
|---|---|---|
| [Should every query run more retrieval stages?](retrieval.md) | Extra searches recovered 11 more top-ten hits on a mixed set. Ten came from constructed cross-session topics. Top-ten recall stayed flat on 151 real questions. | Keep the original question, expand selectively and make model assistance optional. |
| [Should neighboring turns influence ranking?](transfer.md) | Across 1,973 English questions, borrowing missing query terms gained 142 complete evidence sets and lost 77. Two Chinese development sets saw net changes of zero and minus two. | Keep the default ranking. Recheck transfer under equal budgets and measure losses alongside gains. |
| [Does a valid quote support an answer?](citation.md) | Reviewers supported all 51 sampled claims. On constructed controls, strict consensus missed all six speaker mismatches. | Check attribution independently and use semantic judges for evaluation. Revisit if they handle valid paraphrases and hard negatives together. |
| [Can old statements expire automatically?](citation.md) | A lexical detector flagged 12 of 400 implicit conflicts and 9 of 400 unrelated controls. | Keep source history separate from visibility decisions. Ask about current and historical states separately. |
| [Can a tool pointer establish the full text?](engineering.md) | A reference can survive even when the original output is unavailable. | Distinguish retained text from evidence that requires a separate lookup. Document failed checks. |

## How to read the results

A [same-session result](../results/aggregate/negative_results.json) of 96.73% used an in-sample scope. A real query may have no session hint. The 88.08% top-ten result measured retrieval of the assistant reply following a real question. It leaves open how often a fragment can recover an old user quote. A [pilot](../results/aggregate/e2e_pilot.json) completed generation and verification on 39 of 40 questions, yet eight of ten spot-checked answers failed review. Each measure answers a different question.

## Check the evidence

Run these commands from the extracted release. The first script recomputes the paired difference and cluster interval from [group counts](transfer.json), checks published denominators and runs a fresh signed-ledger example where a true quote gives stale advice. The second exercises search and citation verification. The last runs the public regression suite.

```sh
python -m pip install '.[crypto]'
python research/verify.py
python examples/quickstart.py
python -m unittest discover -s tests
```

The release includes aggregates, protocols and synthetic examples. Private messages, held-out questions and production logs stay private. Aggregate checks cannot reconstruct historical rankings. Full benchmark runs need their original datasets and evaluation setups.

Useful follow-ups include blind tests of query intent, paired questions about past and present states, and tool lookups after the original expires or access changes. Report newly recovered evidence, displaced evidence, attribution errors and cost together.
