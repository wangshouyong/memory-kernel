# Memory Kernel

[中文](README.zh-CN.md) · [Self-hosting](docs/SELF-HOST.md) · [Evaluation](docs/EVAL-REPORT-2026-12-11.md)

[Dec 25: End-to-End Full Evaluation of LoCoMo and LongMemEval-S with Category Results and Scoring Boundaries](docs/BENCHMARK-E2E-20261225.md)

Keep the original words behind an agent's answer. Write signed records, search across conversations, recover additional candidates and check a quote against its source. The local example runs without a model or external API.

> **Workbench and issue scope**　The workbench mentioned in our evaluations is a small application built to integrate and test Memory Kernel. It is separate from this repository. The bundled API demo lets you try the memory endpoints. Please keep workbench UI, usability and general app requests out of this issue tracker. For missing records, retrieval errors or incorrect citations, please [report a reproducible case](CONTRIBUTING.md) using the public API, SDK or examples.

## [What we tried, what failed, and why](research/README.md)

Read the [research guide](research/README.md) for the comparisons behind the defaults. Using neighboring turns recovered all required evidence for 142 additional questions on an English benchmark while losing full coverage for 77 others. Two Chinese development sets showed no net gain. The [verification script](research/verify.py) recomputes the interval and runs a citation counterexample on a fresh ledger.

## Try it

Use Python 3.10 or newer in an activated, clean virtual environment. Run the following from the extracted directory.

```sh
python -m pip install '.[crypto]'
python examples/quickstart.py
python -m unittest discover -s tests
```

The example asks for a release date. The first BM25 hit is about a color. One supplemental query finds the original note about Monday. The API verifies that quote and rejects the altered Friday quote. The example reopens the signed ledger, checks its chain and removes its temporary state. See [the code](examples/quickstart.py) for the exact input and checks.

## Choose an interface

| Task | Entry point |
|---|---|
| Append records and verify integrity | `memory_kernel.AnchorLedger` |
| Import, deduplicate and retain records | `planz_ingest`, `planz_dedup`, `planz_retention` |
| Search and recover candidates | `planz_retrieval`, `planz_recall.supplement_recall` |
| Serve the API or call it from Python | `python -m planz_api serve`, `planz_api.sdk.PlanzClient` |
| Integrate model traffic and encrypted slots | `planz_slotstore` with separate keys and upstream configuration |
| Verify a structured claim at a specific offset | `memory_kernel.enforce` |

The kernel uses the standard library. Search requires NumPy. The `crypto` extra supplies encryption support and `dense` installs optional inference runtimes. Bring compatible weights and vectors for dense search. No weights, private conversations or live credentials are included.

## What verification establishes

A matching quotation can be irrelevant to the question or superseded by a later correction. The citation API checks the source and the exact substring. The structured kernel can also check offsets and scenario constraints when given the relevant policy and context. Reject empty quotes at the input boundary. Keep search scope and user permissions explicit, including for supplementary searches. Strict tool ingestion can store only a pointer and summary. Retain the original separately when exact replay matters.

For reproducible checks run `python eval/min_loop_demo.py` and the test suite above. The historical evaluation report distinguishes candidate recall from answer correctness. Its private datasets are excluded.

Code is licensed under [Apache-2.0](LICENSE). Documentation is licensed under [CC-BY-4.0](LICENSE-DOCS.md). See [third-party notices](THIRD-PARTY-NOTICES.md) before redistributing dependencies or models.
