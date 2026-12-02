# Baselines: what was chosen, what was adapted, and what is missing

## 1. Selection criteria

A candidate baseline was admitted only if it satisfied all four:

1. **Task correspondence** — it can consume the same `(subject, object, window,
   analysis_time)` query and emit a ranked event list.
2. **Temporal capability** — either it models time, or its *absence* of temporal
   modelling is itself the point of the control.
3. **Runnable here** — CPU only, no network, no paid API, installs from PyPI.
4. **Licence** — permissive, and no vendored code that would need to be copied.

Criteria 3 and 4 eliminate every published GraphRAG system that requires an LLM for
extraction or summarisation. That trade-off is stated explicitly in §4 rather than
buried.

## 2. Development basis

**No upstream repository was used as a code base.** The package depends only on
numpy / scikit-learn / networkx / PyYAML and is written from the published
descriptions of the standard algorithms:

| Component | Source of the algorithm | Implementation |
|---|---|---|
| BM25 | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009) | `methods/base.py::BM25`, from scratch (~40 lines) |
| LSA / truncated SVD retrieval | Deerwester et al. (1990); standard `sklearn` pipeline | `methods/retrieval.py::LSADenseRetriever` |
| Label-propagation communities | Raghavan, Albert & Kumara (2007) | `networkx.community.label_propagation_communities` |
| Penalised binary segmentation | classic changepoint formulation (BIC-style penalty) | `changepoint.py`, from scratch |

Rationale: each of these is short, well specified, and re-implementing it keeps the
whole comparison inside one reviewable file. The cost is that these controls are
**weaker** than the corresponding published systems, which is discussed in §4.

## 3. The controls, and what each one isolates

All five share the candidate pool, the observation-visibility rule and the output
schema with TERGRA. They differ only in the scoring function.

| Name | Ranked by | Reversal label from | What it isolates |
|---|---|---|---|
| `recent` | event recency | post-hoc stance gap at the top event | the floor: is any structure needed at all? |
| `bm25` | BM25(query, event text) | same | pure lexical relevance |
| `lsa_dense` | cosine in 128-d LSA space | same | dense topical relevance without a graph |
| `graph_community` | static community match + recency | same | *time-agnostic* graph structure (the GraphRAG-community analogue) |
| `changepoint_only` | `exp(-|t_e − τ|/τ_s)` only | TERGRA's detector | the changepoint head with no graph, shift or text |

`graph_community` is the most informative control: it has the graph but throws away
time. Across five seeds it reaches MRR 0.34 ± 0.01 against TERGRA's 0.88 ± 0.04, and the
paired difference is +0.533 [+0.493, +0.573] with TERGRA ahead on 5/5 seeds. The reason
is visible in the same table: `graph_community` attains **R@10 = 1.00 ± 0.00** — it
retrieves every reference event inside the top ten — but R@1 = 0.05. Having a graph
therefore does find the right neighbourhood; only change-relative scoring orders it
first. That is the cleanest available evidence that the gain is "using a graph
conditioned on when the stance moved", not "having a graph". (`EXPERIMENTS` §5.2-5.3.)

### What the baselines cost

All five share the candidate pool, so they read the same 21,176 tokens of event text
per query; only the scoring differs. Per query on the 200-query corpus: `recent` 37 ms,
`graph_community` 39 ms, `lsa_dense` 43 ms, `bm25` 72 ms, `tergra` 107 ms
(`results/multiseed/cost_all.md`). The proposed method is therefore ~2.4x the latency of
the cheapest control and ~1.5x of `bm25`, on one CPU core with no model weights. A
cost-matched comparison would have to give `recent` the same budget it does not use, so
the fair statement is "same wall-clock order of magnitude, different quality", not
"cheaper than everything".

### How the retrieval baselines obtain a reversal label

A retrieval baseline has no change model. Rather than let it abstain (which would
make the reversal head incomparable), it takes its own top-1 event time as a
candidate reversal moment and computes the stance gap in a ±7-day band. This is a
weak-but-fair derivation and is implemented once, in
`methods/base.py::Attributor.posthoc_label`, so it cannot be tuned per method.

### Adaptations that a reviewer should know about

* `lsa_dense` is a **classic** dense retriever, not a neural bi-encoder. The interface
  (`fit` → embeddings → cosine) is the same, so a sentence-transformer is a drop-in
  replacement; it was not used because model weights are not bundled and downloads
  are disallowed in the reference environment.
* `graph_community` uses label propagation, not LLM-written community summaries.
  It therefore tests *graph structure*, not *graph summarisation*. A paper must not
  describe it as "GraphRAG".

## 4. What is missing, and what it costs

The following are the systems a reviewer will expect and that are **not** run here:

* **LinearRAG** (ICLR 2026) — linear-time graph retrieval on large corpora.
* **AGRAG** (ICDE 2026) — advanced graph-based RAG.
* **GRAG** (Findings NAACL 2025) — graph retrieval over networked documents.
* **KG-guided RAG** (NAACL 2025), **ToG-2** (ICLR 2025), **GFM-RAG** (NeurIPS 2025).
* Any LLM-reader variant (e.g. a 7B model answering from the retrieved subgraph).

Why they are absent: all assume a document corpus with multi-hop QA supervision, and
several require an LLM call per query for extraction/summarisation. Neither the data
contract nor the compute budget matches.

What that costs: the repository cannot currently support a claim of the form
"TERGRA outperforms the graph-RAG state of the art". It supports only
"against flat lexical, dense and time-agnostic graph retrieval on this corpus,
changepoint-conditioned graph retrieval ranks reference evidence better".
Before submission, at least LinearRAG and one KG-RAG method must be run under the
same protocol, or the paper must be explicitly framed as a controlled diagnostic
study rather than a SOTA comparison.

## 5. Related work consulted

Titles, venues and DOIs below come from a literature search run while designing this
round; **bibliographic details must be re-verified entry by entry before they enter
the manuscript's `.bib`**. Two of the search records had garbled author strings, so
do not copy them blindly.

### Opinion-side tasks (stance, rumour, fact verification)

| Work | Venue | DOI |
|---|---|---|
| TwiUSD: benchmark + structure-aware LLM framework for user stance detection | ACL 2026 | 10.18653/v1/2026.acl-long.2095 |
| MONTROSE: LLM-driven MCTS self-refinement for cross-domain rumour detection | Findings of ACL 2025 | 10.18653/v1/2025.findings-acl.1106 |
| SINCon: mitigating LLM-generated message injection for rumour detection | ACL 2025 | 10.18653/v1/2025.acl-long.617 |
| RATSD: retrieval-augmented truthfulness stance detection | Findings of NAACL 2025 | 10.18653/v1/2025.findings-naacl.187 |
| LLM-enhanced multiple-instance learning for joint rumour and stance detection | ACM TIST 2025 | 10.1145/3716856 |
| Epidemiology-informed network for robust rumour detection | WWW 2025 | 10.1145/3696410.3714610 |
| MRR-FV: multi-hop retrieval and reasoning for fact verification | AAAI 2025 | 10.1609/aaai.v39i24.34802 |
| Graph-enhanced defence framework for explainable fake-news detection | ACM TOIS 2026 | 10.1145/3810244 |

### Graph retrieval / graph RAG

| Work | Venue | DOI |
|---|---|---|
| LinearRAG: linear graph retrieval on large-scale corpora | ICLR 2026 | 10.48550/arXiv.2510.10114 |
| When to use graphs in RAG (diagnostic study) | ICLR 2026 | 10.48550/arXiv.2506.05690 |
| AGRAG: advanced graph-based RAG | ICDE 2026 | 10.1109/ICDE65706.2026.00110 |
| Graph RAG: a survey | ACM TOIS 2025 | 10.1145/3777378 |
| GRAG: graph retrieval-augmented generation | Findings of NAACL 2025 | 10.18653/v1/2025.findings-naacl.232 |
| Knowledge-graph-guided RAG | NAACL 2025 | 10.18653/v1/2025.naacl-long.449 |
| Think-on-Graph 2.0 | ICLR 2025 | 10.48550/arXiv.2407.10805 |
| GFM-RAG: graph foundation model for RAG | NeurIPS 2025 | 10.52202/085713-1222 |
| CausalRAG: causal graphs in RAG | Findings of ACL 2025 | 10.18653/v1/2025.findings-acl.1165 |
| GroundRAG: evidence-verified multi-hop reasoning on lightweight graphs | Findings of EMNLP 2026 | 10.18653/2026.findings-emnlp.336 |
| EventRAG: enhancing generation with event knowledge graphs | ACL 2025 | 10.18653/v1/2025.acl-long.830 |
| FinKario: event-enhanced automated construction of a financial KG | ACL 2026 | 10.18653/v1/2026.acl-long.446 |

`When to use graphs in RAG` and `LinearRAG` are the two most direct precedents for
this repository's framing: the former argues that graph structure pays off only under
specific conditions, the latter that graph retrieval can be made linear. TERGRA's
`tergra_no_graph` and `tergra_no_temporal` ablations are the direct analogue of that
argument for the opinion-reversal setting.

## 6. Running the baselines

```bash
kgor run --config configs/default.yaml --methods baselines            --run-name baselines
kgor run --config configs/default.yaml --methods tergra_no_graph      --run-name ablate_graph
kgor run --config configs/default.yaml --methods tergra_no_changepoint --run-name ablate_cp
```

`tergra_leaky` exists so the availability cutoff can be shown to matter. It is
refused unless `--allow-leaky` is passed, and it must never be reported next to the
fair comparison.
