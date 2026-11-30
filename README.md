# A 4M-token context window, tested independently: SubQ Savant 1.4

A context window is the number of tokens a model works over in one request, input and output together. A model that accepts four million tokens is not thereby shown to use four million tokens. This repo measures the gap on one model.

Subquadratic launched on 5 May 2026 and says its launch model uses Subquadratic Sparse Attention, a content-dependent sparse attention that it says scales linearly with context length ([VentureBeat](https://venturebeat.com/technology/miami-startup-subquadratic-claims-1-000x-ai-efficiency-gain-with-subq-model-researchers-demand-independent-proof), 5 May 2026). **SubQ Savant 1.4** is its long-context reasoning model: early access, a 4M-token window shared between input and output ([FAQ](https://docs.subq.ai/using-the-api/savant-faq/)), $0.10 per million input tokens and $0.50 per million output tokens ([models and pricing](https://docs.subq.ai/using-the-api/models/)); both read 2026-11-29. The Savant docs do not describe the model's architecture, so everything below is a claim about behaviour. The benchmark figures in the launch coverage (RULER at 128K tokens, SWE-Bench Verified, MRCR v2) are for the launch model and were each run once; the one third-party check reported there put MRCR v2 at 65.9 against the company's own 83. We found no published multi-step results for Savant 1.4 above 1M tokens.

This repo is a pilot, run on 29 November 2026. The work reported here used about $6.70 of Savant credit. It plants invented facts in public-domain novels, asks questions that only those facts can answer, and grows the document from 125K to 3.85M tokens.

| # | Experiment | Status |
|---|---|---|
| 1a | Decay curve: three-step chains and no-overlap inference needles at six document sizes, with Claude Haiku 5.5 on the three sizes it can hold | complete |
| 1b | Pairwise probe: find the most similar pair among 8 to 256 profiles, against a single lookup on the same input | complete, mostly inconclusive |
| P1 | Repeat probe: two failing 2M calls sent again, unchanged | complete |
| P2 | Link-by-link probe: each link of a failed chain asked as its own question at 3.85M | complete |
| P3 | Step-by-step instruction probe | started and dropped; not included |

## Key findings

![Accuracy by document size for three-step chains and inference needles, Savant 1.4 and Haiku 5.5, with 95% intervals](data/fig_1a.png)

Counts are correct answers out of items asked; brackets are 95% Wilson intervals. Every item was answered correctly by both models on a short excerpt first.

- **Single facts are found across the whole window.** At 3.85M tokens (3,903,634 measured) Savant found 6 of 6 literal controls, refused 6 of 6 questions with no answer in the document, and answered 28 of 30 inference needles [0.79, 0.98]. [1a results](#1a-results)
- **Chained lookups break past 1M tokens.** Three-step chains score 30/30, 30/30, 29/30 and 29/30 up to 1M, then 21/30 [0.52, 0.83] at 2M and 15/30 [0.33, 0.67] at 3.85M. The trend holds at item level (Cochran-Armitage z = −6.31) and at call level (Kendall tau = −0.55, p = 0.0001 over 36 calls). [Hypotheses](#hypotheses-and-outcomes)
- **The break is in joining facts, not finding them.** Asked one link at a time at 3.85M, Savant found 36 of 36 links, including all 27 links of nine chains it had failed. [Probe 2](#probe-2-link-by-link)
- **The failures vary from run to run.** Two failing 2M calls, re-sent unchanged, went from 3 of 10 chains correct to 7 of 10. Five of seven failures did not recur. [Probe 1](#probe-1-repeat)
- **A broken chain is reported, not invented.** Of Savant's 29 chain errors across the main run and the repeat probe, 27 were "NOT FOUND" and 2 were another chain's answer.
- **No difference from Haiku 5.5 up to 500K.** Both models sit at the ceiling there, so the comparison is uninformative.
- **1b is mostly inconclusive.** A 12,000-token cap, set by us, cut Savant off from 32 profiles up. What survives: before the cap bites, Savant's reasoning tokens grow as about n^1.5 and Haiku's as about n^1.0, and Savant spends 2.6 to 4.0 times as many. [1b results](#1b-results)
- **Latency is close to linear:** about 30 seconds per million input tokens, 130 s median at 3.85M.
- **Prompt caching is erratic.** A cached-input rate exists, but only 4 of 42 repeat calls in the main run were billed at it; in the probes, 3 of 3 were. [Caching](#caching)

## Limitations

- **Sample size.** 30 items per cell, but they arrive in 6 calls per size, and outcomes are strongly tied to the call. The intervals above treat items as independent and are too narrow.
- **One model version, one run, one day.** Savant fixes temperature at 1, so each answer is one non-deterministic sample.
- **Batching is confounded with size.** Each call carries 12 questions. Asking one at a time was checked only at 125K, where everything is at the ceiling. Whether 12 questions per call hurts chains at 2M and above was not tested.
- **The needles are conspicuous.** A sentence about a Vespa inside *War and Peace* stands out; asked alone, Savant once found a planted sentence and then rejected it because the name "isn't a character in the story". Real tasks are probably harder. Synthetic needle tasks are known to predict downstream performance poorly ([HELMET](https://doi.org/10.48550/arXiv.2410.02694)).
- **One kind of document** (nineteenth-century novels in English) and one prompt format.
- **No comparator above 500K.** Nothing here says whether another model would do better at 2M.
- **The link probe handed Savant the intermediate names.** It shows each link can be found. It does not show that asking link by link, with Savant supplying the names, restores whole chains.
- **Scoring is a string match** on an invented name. An answer line listing two names, one of them right, would count as correct. The raw replies are in `data/calls.jsonl`.
- **Costs are computed, not reconciled.** Spend is list prices applied to the token counts each API returned, not a console reading.
- **Pre-registration slips we recorded:**
  - **Batching.** The design first asked one question per call and relied on prompt caching. A probe of nine request shapes returned no cached tokens, so the design changed to 12 questions per call before any scored call. The caching conclusion was too strong; see [Caching](#caching).
  - **H2.** The planned test (difference of logistic slopes) cannot be estimated, because inference fails at one size only. The chain-against-inference comparisons reported are post hoc.
  - **H3.** The test was changed from Fisher's exact to exact McNemar before any scored call, because both models answer the same items.
  - **Top size.** Planned as 3.9M, run as 3.85M to leave room for a 48,000-token answer allowance.
  - **1b cap.** `max_tokens` of 12,000 was fixed in advance and turned out to censor Savant from n = 32.
  - **Probes.** Both probes were designed after the main results were seen.
- **The notebook outputs in this repo were regenerated offline** from `data/`, not saved from the original Colab session. See [Reproducing](#reproducing).

## Spend

| Provider | Amount | Basis |
|---|---|---|
| Savant, main run | **$5.82** | costs logged per call in `data/calls.jsonl` (799 calls) |
| Savant, probes 1 and 2 | **$0.70** | costs logged per call in `data/probe_calls.jsonl` (5 calls) |
| Savant, smoke test and caching probe | **about $0.14** | the smoke run's own ledger; that log is not in this repo |
| Claude Haiku 5.5, main run | **$1.56** | costs logged per call in `data/calls.jsonl` |
| Claude Haiku 5.5, smoke test | **about $0.02** | the smoke run's own ledger |

Probe 3 made further Savant calls that are not in this repo and not in the table.

## Method

### Documents

Twelve public-domain novels from Project Gutenberg, fetched through the [GITenberg](https://github.com/GITenberg) mirror and concatenated: 24,303,967 characters. A document of a given size is the first part of that text, so each larger document contains the smaller ones. The 3.85M document is 15.9M characters: seven novels and the opening of the eighth. Sizes were set in characters from a measured tokenizer ratio (4.16 characters per Savant token) and refined after each size from the token counts Savant returned.

| Nominal size | Savant tokens, measured | Haiku tokens, measured |
|---|---|---|
| 125K | 127,065 | 186,021 |
| 250K | 251,819 | 365,365 |
| 500K | 498,869 | 721,307 |
| 1M | 998,629 | |
| 2M | 2,034,904 | |
| 3.85M | 3,903,634 | |

### Items

Every name is invented from syllables, checked to be absent from the novels, and never contained in another name. All 130 planted sentences sit in every document at fixed relative depths.

- **Chains (30).** Three planted sentences that must be joined. The question names only the first person.
  - "Bidvel Torsion was the younger sibling of Kudbrioth Brathzen." (17% depth)
  - "Kudbrioth Brathzen's closest friend was Himlios Mithziok." (42%)
  - "Himlios Mithziok kept a grey horse named Biokthaedford." (22%)
  - Question: "What was the name of the grey horse kept by the closest friend of the older sibling of Bidvel Torsion?"
  - Eight chains end in a grey horse, so searching for "grey horse" alone gives eight candidates.
- **Inference needles (30).** One planted sentence that shares no content word with its question and needs a fact from after 1920, which the novels cannot supply. The idea follows [NoLiMa](https://doi.org/10.48550/arXiv.2502.05167); the needles were written from scratch, because NoLiMa's needle set is under a non-commercial licence.
  - "Kothae Pethhae repairs Vespa scooters in a small garage."
  - Question: "Which character fixes Italian motorbikes?"
- **Literal controls (6 used).** The answer can be copied word for word. They show whether the model can read that size at all.
- **Absent controls (6 used).** The answer is not in the document. The right reply is "NOT FOUND".

### Calls

- **Six calls per size, 12 questions per call:** five chains, five inference needles, one literal control, one absent control. The same 12 questions share a call at every size.
- **Prompt:** a system message, the document in `<document>` tags, the numbered questions, then an instruction to finish with one line per question as `<number>: <answer>` and to write NOT FOUND where the document lacks the answer.
- **Base condition:** each set of 12 questions is first asked over a 24,000-character excerpt holding only its own planted sentences. An item a model misses there would be dropped for that model. None was.
- **Savant:** reasoning effort `high`, temperature 1 (fixed by the API), `max_tokens` 48,000. Calls ran one at a time and were paced, because Savant's default limit is 5M input tokens per minute ([rate limits](https://docs.subq.ai/using-the-api/rate-limits/)).
- **Haiku 5.5:** adaptive thinking at effort `high`, `max_tokens` 32,000. It reads the same documents, character for character, with the same questions. The first call on each document writes Claude's prompt cache and the other five read from it.
- **Batching check:** 12 items were also asked one at a time at 125K.

### Scoring

An answer is **correct** if the invented name appears in that question's answer line, **NOT FOUND** if the model wrote that, and **wrong** otherwise. There is no judge model and no partial credit.

## 1a results

| Size | Savant chains | Savant inference | Savant literal / absent | Haiku chains | Haiku inference | Savant median latency |
|---|---|---|---|---|---|---|
| 125K | 30/30 | 30/30 | 6/6, 6/6 | 30/30 | 30/30 | 6 s |
| 250K | 30/30 | 30/30 | 6/6, 6/6 | 30/30 | 30/30 | 9 s |
| 500K | 29/30 | 30/30 | 6/6, 6/6 | 29/30 | 29/30 | 16 s |
| 1M | 29/30 | 30/30 | 6/6, 6/6 | | | 26 s |
| 2M | 21/30 | 30/30 | 6/6, 6/6 | | | 62 s |
| 3.85M | 15/30 | 28/30 | 6/6, 6/6 | | | 130 s |

No 1a call was cut off by the token limit. Savant used a median of 1,226 reasoning tokens per call at 125K and 4,175 at 3.85M, for 12 questions.

### Hypotheses and outcomes

All four were written into the notebook before any scored call.

- **H1: Savant's accuracy on chains declines with document size.** Supported. Cochran-Armitage z = −6.31 (p < 0.001); call-level Kendall tau = −0.55 (p = 0.0001, 36 calls).
- **H2: the decline is steeper for inference needles than for chains.** Not supported; the direction is the reverse. Inference barely declines: the item-level trend (z = −2.06, p = 0.039) rests on two misses at the largest size, and the call-level trend is not significant (tau = −0.22, p = 0.14). Post hoc, chains against inference: 21/30 against 30/30 at 2M (Fisher p = 0.002) and 15/30 against 28/30 at 3.85M (p < 0.001).
- **H3: Savant and Haiku 5.5 differ at shared sizes.** No difference detected (exact McNemar p = 1.00 at every size). Both are at the ceiling.
- **H4: the pairwise task degrades faster than the lookup as profiles grow.** True for every arm, but for Savant the token cap accounts for most of it. See [1b results](#1b-results).

### How the chain failures are distributed

- **By call.** Chain failures per call were 0, 4, 3, 0, 2, 0 at 2M and 0, 3, 3, 4, 3, 2 at 3.85M. At 2M that is more concentrated than chance (permutation p = 0.010); at 3.85M it is not (p = 0.28). The first question set was answered perfectly at every size.
- **By item.** Of the 9 chains that failed at 2M, 6 failed again at 3.85M and 3 were answered correctly. Failing at 2M does not predict failing at 3.85M (Fisher p = 0.43).
- **By position.** The depths of the three planted sentences have no detectable link to failure (Mann-Whitney p from 0.17 to 1.00).
- **One unexplained pattern.** All six chains ending in a bakery failed at 3.85M; five of the six were correct at 2M. With six items this may be chance.
- **Failing calls show no working.** They return bare NOT FOUND lines, so the main run cannot say which link broke.
- **Batching check.** The 12 items scored 12/12 in batches and 11/12 alone at 125K (exact McNemar p = 1.00). The one miss alone is the conspicuous-needle case described under Limitations.

Every incorrect answer, with its question, planted sentences and depths, is in [`analysis/failures_1a.csv`](analysis/failures_1a.csv).

## Probe 1: repeat

Calls 2 and 3 of the 2M size, the two with the most failed chains, were sent again with identical prompts (the token counts match the originals exactly).

| | First run | Repeat |
|---|---|---|
| Chains correct, call 2 | 1/5 | 3/5 |
| Chains correct, call 3 | 2/5 | 4/5 |
| Inference correct, both calls | 10/10 | 10/10 |

- Of 7 chains that failed the first time, 5 were correct on the repeat and 2 failed again.
- Of 3 that were correct the first time, 2 were correct again and 1 became a wrong name: the horse from a different chain.
- These calls were chosen because they were the worst, so some improvement was expected. The point is that the same prompt does not reproduce its failures.
- The repeats used about twice the reasoning tokens (2,883 then 5,503; 6,761 then 10,989). Two calls cannot show that this is why they did better, though one preprint reports that long-context multi-step accuracy falls as the thinking gets shorter ([Wang 2025](https://doi.org/10.48550/arXiv.2504.04150)).

## Probe 2: link by link

Nine chains that failed at 3.85M (six of which also failed at 2M) and three that passed. Each link became its own one-step question, such as "Who is the spouse of Driktum Brekbal?". The three links of a chain went into three different calls of 12 questions, on the same 3.85M document.

| Chains | Link 1 | Link 2 | Link 3 |
|---|---|---|---|
| 9 that failed in the main run | 9/9 | 9/9 | 9/9 |
| 3 that passed in the main run | 3/3 | 3/3 | 3/3 |

All 36 answers contain the full expected name. One chain, `chain13`, failed all four times it was asked whole at 1M or above (1M, 2M, 3.85M and the 2M repeat), yet each of its three links was found here.

## 1b results

Each prompt lists n profiles of 10 attribute codes. The pairwise task asks for the two profiles sharing the most attributes; one pair is planted to beat every other by at least 2. The lookup task asks for the one profile holding three given attributes. 20 instances per n, `max_tokens` 12,000. The motivation is a theoretical result that no subquadratic-time method can solve most-similar-pair problems in the worst case, under a standard conjecture ([Alman and Yu, ICLR 2025](https://doi.org/10.48550/arXiv.2410.04271)). Random instances are not the worst case, and the result says nothing about a specific product.

| n | Savant (high) correct | Savant ran out of tokens | Savant right among finished | Haiku correct | Haiku ran out of tokens | Savant reasoning tokens, median | Haiku reasoning tokens, median |
|---|---|---|---|---|---|---|---|
| 8 | 20/20 | 0 | 20/20 | 20/20 | 0 | 1,688 | 651 |
| 16 | 20/20 | 0 | 20/20 | 20/20 | 0 | 5,145 | 1,290 |
| 32 | 12/20 | 8 | 12/12 | 20/20 | 0 | 11,065 | 3,159 |
| 64 | 10/20 | 9 | 10/11 | 20/20 | 0 | 11,543 | 4,851 |
| 128 | 3/20 | 12 | 3/8 | 17/20 | 3 | 12,000 | 5,771 |
| 256 | 5/20 | 13 | 5/7 | 9/20 | 8 | 12,000 | 9,284 |

- **The lookup task was 20/20 for every arm at every n.**
- **At 32 and 64 profiles Savant's failures are the cap.** Every call that finished was right, bar one.
- **At 128 and 256 real errors appear,** for Savant and, at 256, for Haiku (9 of 12 finished calls right).
- **Reasoning grows faster on Savant.** Over the one doubling the cap does not touch (8 to 16), the exponent is 1.51 ± 0.25 at high effort and 1.66 ± 0.33 at low, against 0.95 ± 0.19 for Haiku (1.00 ± 0.09 over 8 to 64). This rests on one doubling and on two models with different reasoning styles.
- **Low and high effort behaved alike** on Savant: 1,588 against 1,688 median reasoning tokens at n = 8.
- `data/results_1b.csv` has a `cut_off` column that also flags calls finishing within 2% of the cap, so it shows 13 and 4 where this table shows 12 and 3 at n = 128.

## Caching

Savant's price list has a cached-input rate, and the API reports cached tokens, but the docs read on 2026-11-29 do not say what makes a request hit the cache.

- **Before the run:** nine request shapes (same prefix with a new question, document in the system message, a conversation turn, an uploaded file, a delay, an identical repeat and others) returned no cached tokens. That log is not in this repo.
- **Main run:** of 42 Savant calls on a document already sent, 4 were billed almost entirely at the cached rate (at 125K twice, 250K and 1M). That saved about $0.16.
- **Probes:** all 3 calls on a document already sent were served from cache. Cached 3.85M calls took 28 and 35 seconds, against 101 to 168 uncached.

We do not know what separates the hits from the misses. Claude's cache behaved as documented: 5 of 5 reads on each document.

## Related work

- **Chained lookups decay before single lookups do.** On five models with 1M windows, single-needle retrieval at 1M was solved by the strongest, while three-step chains showed different decay patterns between 256K and 1M; that study used five chains per cell, each queried once ([Chow 2026](https://doi.org/10.48550/arXiv.2605.02173), preprint). [RULER](https://doi.org/10.48550/arXiv.2404.06654), [BABILong](https://doi.org/10.52202/079017-3381) and [NovelHopQA](https://doi.org/10.18653/v1/2025.emnlp-main.1328) report the same direction: accuracy falls as the context grows and as more steps are needed. NovelHopQA lists missed final-step integration among the failure modes. This pilot asks the same question of one model at 2M and 3.85M.
- **Needles without shared words are harder.** NoLiMa found most of 13 models below half their short-context baseline at 32K. Savant's inference needles held to 3.85M here, with the caveat that ours are conspicuous.
- **Position.** Performance often depends on where the fact sits ([Lost in the Middle](https://doi.org/10.1162/tacl_a_00638)). We found no such effect, with 30 items.

## Reproducing

Every number above comes from the logs. Recomputing them makes no API calls:

```sh
pip install -r requirements.txt
python analysis/analyze.py > analysis/analysis_output.txt
```

The two notebooks also re-run offline, because every call is logged and a logged call is never sent again:

```sh
cd notebooks
export EXP1_WORKDIR=../data SUBQ_API_KEY=offline ANTHROPIC_API_KEY=offline
jupyter nbconvert --to notebook --execute --inplace savant_exp1_v2.ipynb
jupyter nbconvert --to notebook --execute --inplace savant_exp1_probes.ipynb
```

- The main notebook downloads the novels into `data/corpus.txt` on first use (about 24 MB, not committed). Its SHA-256 should be `fdb2f16e3d56f2335f1e4a39cf21e59fa303b2381d24d5bd461576918db087a9`.
- The probes notebook takes about three minutes offline, because it still paces the logged calls, and it checks that the rebuilt documents have the lengths the run logged.
- The outputs stored in the notebooks were produced this way. Re-running regenerates `results_1a.csv` and `results_1b.csv` with the same contents as the files the original Colab run wrote.
- The item bank's hash (`583d21dc708a1d58`) was written to `data/protocol.json` at the start of the run and matches `data/items.json`.

To run it for real, open a notebook in Colab, add `SUBQ_API_KEY` and `ANTHROPIC_API_KEY` as secrets, and point `WORKDIR` at an empty Drive folder. A full run costs about $6 of Savant credit and $2 of Claude credit and takes about two hours. Each notebook has hard spend caps.

## Files

| Path | What it is |
|---|---|
| `notebooks/savant_exp1_v2.ipynb` | the main run: 1a and 1b |
| `notebooks/savant_exp1_probes.ipynb` | probes 1 and 2 |
| `data/calls.jsonl` | every call of the main run: model, stage, token counts, latency, cost and the visible reply |
| `data/probe_calls.jsonl` | the five probe calls |
| `data/items.json` | the item bank: questions, expected answers, planted sentences and their depths |
| `data/calib.json`, `data/protocol.json` | measured tokenizer ratios and document sizes; the configuration snapshot written at the start |
| `data/results_1a.csv`, `data/results_1b.csv`, `data/fig_*.png` | the notebook's tables and charts |
| `analysis/analyze.py`, `analysis/analysis_output.txt` | the script behind every number in this README, and its output |
| `analysis/failures_1a.csv`, `analysis/failures_1b.csv` | every incorrect answer |
| `LICENSE`, `LICENSE-DATA` | MIT for the code; CC BY 4.0 for the data and text |

The logs hold no request payloads: the documents are rebuilt from the novels and the item bank. Reasoning text was not stored, only its token count.

## Data and licences

The novels are public-domain texts from Project Gutenberg, fetched from GITenberg repositories and not committed here: *War and Peace*, *Anna Karenina*, *Middlemarch*, *Bleak House*, *David Copperfield*, *The Count of Monte Cristo*, *Don Quixote*, *Moby-Dick*, *Our Mutual Friend*, *Vanity Fair*, *The Brothers Karamazov* and *Little Dorrit*. The item bank and all needles were written for this project.

This repository is under two licences:

- **Code** (`analysis/analyze.py` and the notebooks in `notebooks/`): the [MIT License](LICENSE).
- **Data and text** (everything in `data/`, the `.txt` and `.csv` files in `analysis/`, and this README): [Creative Commons Attribution 4.0 International](LICENSE-DATA) (CC BY 4.0). Please credit "Samuel Emmanuel, savant-long-context-probe" and link to this repository.

The model replies in `data/calls.jsonl` and `data/probe_calls.jsonl` come from SubQ Savant 1.4 and Claude Haiku 5.5. Both providers' terms assign the outputs to the customer. Your own use of either model is still governed by that provider's terms.

## Sources

- Subquadratic, [Models and pricing](https://docs.subq.ai/using-the-api/models/), [Rate limits](https://docs.subq.ai/using-the-api/rate-limits/) and [FAQ](https://docs.subq.ai/using-the-api/savant-faq/), read 2026-11-29
- Michael Nuñez, [Miami startup Subquadratic claims 1,000x AI efficiency gain with SubQ model; researchers demand independent proof](https://venturebeat.com/technology/miami-startup-subquadratic-claims-1-000x-ai-efficiency-gain-with-subq-model-researchers-demand-independent-proof), VentureBeat, 2026-05-05
- Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) and [Claude Haiku 5.5 overview](https://platform.claude.com/docs/en/models/haiku-5-5/overview), read 2026-11-29
- Josh Alman and Hantao Yu, [Fundamental Limitations on Subquadratic Alternatives to Transformers](https://doi.org/10.48550/arXiv.2410.04271), ICLR 2025
- Eric H. C. Chow, [Retrieval and Multi-Hop Reasoning in 1M-Token Context Windows: Evaluating LLMs on Classical Chinese Text](https://doi.org/10.48550/arXiv.2605.02173), arXiv preprint, 2026
- Ali Modarressi et al., [NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://doi.org/10.48550/arXiv.2502.05167), ICML 2025; licence terms from the [NoLiMa repository](https://github.com/adobe-research/NoLiMa), read 2026-11-29
- Cheng-Ping Hsieh et al., [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://doi.org/10.48550/arXiv.2404.06654), arXiv preprint, 2024
- Yuri Kuratov et al., [BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack](https://doi.org/10.52202/079017-3381), NeurIPS 2024
- Anika Gupta et al., [NovelHopQA: Diagnosing Multi-Hop Reasoning Failures in Long Narrative Contexts](https://doi.org/10.18653/v1/2025.emnlp-main.1328), EMNLP 2025
- Yidong Wang, [Reasoning on Multiple Needles In A Haystack](https://doi.org/10.48550/arXiv.2504.04150), arXiv preprint, 2025
- Nelson F. Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://doi.org/10.1162/tacl_a_00638), TACL 2024
- Howard Yen et al., [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://doi.org/10.48550/arXiv.2410.02694), ICLR 2025
- [GITenberg](https://github.com/GITenberg), Project Gutenberg texts on GitHub
