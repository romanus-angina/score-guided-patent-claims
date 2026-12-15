# Score-guided patent claim experiments

Reimplementation and measurement harness for Sharma (2026), "Multi-objective patent claim formulation and optimization using agentic generative AI architecture." The code drafts a claim from a Harvard USPTO Patent Dataset (HUPD) disclosure, scores it on six local metrics, and compares a score-guided edit loop with simpler baselines at the same iteration budget.

## Setup

Python 3.11 is required.

```bash
cd "/path/to/ELEC 425"
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('wordnet_ic')"
```

Copy the environment template and fill in keys. The file is gitignored. Nothing in the code prints key values.

```bash
cp .env.example .env
```

`.env` names:

```
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
HF_TOKEN=
```

`HF_TOKEN` is optional. HUPD is public. The two API keys are required before `build-dkg`, `run`, `smoke`, `judge`, or `concurrency-sweep`.

## Models, prices, and budget

Edit `config.yaml`. Every weight, threshold, and scale that this project chose lives there.

- `models.generator` is the pipeline model. Default `openai/gpt-4.1-mini`.
- `models.judge` is the outside judge and must be a different provider. Default `anthropic/claude-sonnet-5-5`.
- `prices` is USD per 1 million tokens. Cost accounting uses this table only.
- `budget_usd` is a hard cap per provider, summed across every run under `runs/`. A call whose estimated cost (tiktoken input count plus that stage's `max_tokens`) would cross the cap is not sent. The run writes `metadata.json` with `aborted: budget` and can be resumed.

Generator calls use temperature 0 unless `best_of_n` is enabled. If a provider rejects `temperature`, the wrapper retries once without it, logs a warning, and sets `temperature_not_applied` in the run metadata.

Every model call goes through `patentagent/llm.py`. If LiteLLM does not recognize the model name, that wrapper falls back to the OpenAI or Anthropic SDK.

## Command sequence

From the repository root, with the virtualenv active:

```bash
python -m patentagent estimate-cost
python -m patentagent prepare-data
python -m patentagent build-dkg --run-id main --patents all
python -m patentagent dkg-inspect APPLICATION_ID --run-id main
python -m patentagent smoke
python -m patentagent run --condition all --patents all --run-id main
python -m patentagent judge --run-id main
python -m patentagent export-review --run-id main
python -m patentagent import-review --run-id main --file results/manual_review.csv
python -m patentagent analyze --run-id main
```

`concurrency-sweep` is separate and off by default. Run it only when you want the RQ3 concurrency measurement:

```bash
python -m patentagent concurrency-sweep
```

`run` accepts `--condition single|naive|score_guided|all`, `--patents all|<n>|<id,id>`, and `--stop-eps`. The default convergence threshold is 0, so a run takes every configured iteration. `--stop-eps` turns early stopping on for that process. Finished patents are skipped on a rerun.

`analyze` reads `runs/<run-id>/` and writes `results/`. Sections whose inputs are missing are skipped with a message.

Tests:

```bash
pytest
```

## What a run stores

```
runs/<run-id>/calls.jsonl          one JSON line per model call
runs/<run-id>/local.jsonl          local stage timings
runs/<run-id>/dkg/<patent>.json
runs/<run-id>/patents/<patent>/initial.json
runs/<run-id>/patents/<patent>/{single,naive,score_guided}.json
runs/<run-id>/judgments/<patent>.json
runs/<run-id>/resume/              crash-resume cache for that run
runs/cache/                        dev-only content cache, off unless content_cache_enabled
```

The resume cache is keyed by run, patent, condition, iteration, stage, and attempt. It replays a call that already finished if the process died before the iteration was saved. A repeated prompt in a later iteration is a new API call. Each call logs `would_have_cached` when that prompt hash has already appeared in the same run, which is the prompt-level hit rate E4 reports. `llm.content_cache_enabled` turns on the old prompt cache for development and is false for the full run. `llm.cache_enabled: false` disables the resume cache. The concurrency sweep turns it off for the measured edits.

`data/processed/patents.jsonl` is the pipeline input and contains no claims. `data/processed/held_out_claims.jsonl` is read only by the judge and the analysis. `data/raw/` and `runs/` are gitignored.

## Expected cost

`estimate-cost` is the source of truth. It uses the token planning numbers in `config.yaml` under `estimate.tokens` and the price table. With the defaults (30 patents, 30 iterations, best-of-n off, compliance every 10 iterations, three judge pairs each run twice):

| Piece | USD from `estimate-cost` |
| --- | --- |
| Generator, full plan | 3.92 |
| Judge, full plan | 1.21 |
| Full plan total | 5.12, under the 8.00 / 8.00 caps |
| Smoke (3 patents, 5 iterations, judge included) | 0.20 |

These are planning estimates, not invoices. Real descriptions are shorter than the planning input because of the 6,000-token cap, so a measured run should land lower. Smoke refuses to start if its own estimate exceeds $1. The full `run` is a separate step and should be started only after smoke looks right.

The concurrency sweep repeats uncached score-guided edits at four concurrency levels. Leave it until the main run is done.

## Metrics

Utility is

```
U = (B + N + F + D + (1 - A) + (1 - K)) / 6
```

All six scores are in `[0, 1]` and are computed locally with spaCy, WordNet, and `sentence-transformers/all-MiniLM-L6-v2` on CPU. Resnik information content is computed from NLTK's Brown table (`ic-brown.dat`) because current NLTK does not expose `Synset.information_content`. A synset missing from that table is given `missing_in_brown_count` (1, the rarest observed noun). Definitions and every constant are in `config.yaml` and `patentagent/metrics/`.

The submitted score-guided claim is the best-U claim. The last-iteration claim is stored too, and E1 reports both.

## Deviations from Sharma (2026)

The paper leaves several implementation choices unspecified, and this project changes others on purpose.

- The orchestrator is rule-based. Sharma uses an LLM orchestrator. Headroom is `1 - score` for B, N, F, and D, and the score itself for A and K. Stagnation is computed per metric, because a single global factor would not change which metrics are selected. `priority = headroom * (0.5 + 0.5 * stagnation)`. PRESERVE means that metric's contribution to U fell by more than `preserve_drop` on the last iteration (for A and K, a higher raw score is a worse contribution). PRESERVE takes precedence over IMPROVE. A no-op edit puts its IMPROVE targets in a tabu set for the next `tabu_iterations` (3) iterations, and the refiner is given the next-ranked metrics, including one immediate retry. After that filter, the lowest higher-is-better metric whose headroom exceeds `forced_improve_headroom` (0.2) is placed in IMPROVE at least once every `forced_improve_every` (3) iterations. On the valve-seal smoke claim that metric is F.
- Triples come from one LLM extraction call, not OpenIE. Entity types are the fixed list in `dkg.entity_types`. Names are lowercased and the head noun is lemmatized.
- The novelty subgraph G_N is the induced subgraph on the `novelty_top_k` nodes with the highest betweenness centrality in the undirected graph, plus their direct neighbors.
- Iteration count is 30, not 100. The live convergence threshold is 0 so every logged trajectory is complete. E4 replays early stopping offline for eps in `{0, 0.001, 0.0025, 0.005, 0.01, 0.02}` with patience 3. A replay stops when the last three utility deltas are all `<= eps`.
- The sample is 10 accepted HUPD applications per domain (computing `G06F`, telecom `H04L`/`H04W`, mechanical `F16`), not the paper's ~1,000 patents. `CONT-ACCEPTED` is excluded. Summary plus detailed description must be under 6,000 cl100k tokens. Loading starts from the January 2016 HUPD sample archive. A configured fallback year is downloaded only if a domain is still short.
- The generator is `gpt-4.1-mini`, not GPT-4.1. The outside judge is Claude, a different provider, and was not part of the paper.
- Breadth, novelty, detectability, fidelity, abstraction, and complexity use the constants in `config.yaml`. Equal weights inside B and K are the ones specified by the study design.
- Effective breadth averages cosine similarity of changed entities to the closest initial-claim entity. If any similarity is below `min_effective_similarity` (0.5), that minimum multiplies the mean (`breadth.effective_penalty: multiply_by_min`). The initial claim scores 1 on this part.
- The observability table (`patentagent/metrics/observability_table.yaml`, 50 categories) is original to this repo. Keyword matches are whole-word; the longest keyword wins. An embedding match to the category name is used only at or above `observability_min_similarity` (0.35). Otherwise the entity scores `default_observability` (0.5).
- Fidelity is the fraction of seven boolean checks: preamble, transition, at least one element, antecedent basis, consistent terminology, single sentence, and element order. Introducers are `a`, `an`, `one or more`, `at least one`, and `a plurality of`.
- Abstraction is `sigmoid(k * (r - r0))` with `k = 4` and `r0 = 0.45`, chosen so `data/reference/chair_example.txt` scores A < 0.2. The functional-verb list is in config. A verb on that list counts, as does any other non-auxiliary verb whose subject is not a structural noun. Structural nouns are claim entities whose DKG type is component, material, or user_interface, or whose WordNet hypernym chain hits `artifact.n.01`.
- The three conditions share one initial claim. Naive edits see the description and the instruction "Improve this patent claim." They do not see scores. Compliance runs every 10 iterations for both loops, and its issues are appended as constraints.
- The judge compares the score-guided best-U claim, the naive last claim, and the single-shot claim. Each pair is shown twice with the order swapped. A condition wins only if it wins both orders. Identical claims after normalization are recorded as a tie and the judge is not called. The judge model does not accept temperature, so those calls use the provider default and judge responses are cached by patent, pair, and order. Filed-claim coverage is not an input to the loop. It reports recall, precision, and F1 in a lenient form (lemma, normalized surface, or embedding) and a strict form (lemma only).
- `best_of_n` can sample `max_iters` drafts at temperature 0.7 and keep the highest U. It is implemented and disabled (`best_of_n.enabled: false`).
- `data/reference/sharma_table2.csv` contains the two percent changes stated in the public abstract (breadth +29.7%, abstraction risk -40.9%). Absolute Table II cells are blank until the paper table is pasted over that file. E1 prints those columns as blank rather than inventing them.
- `data/reference/chair_example.txt` is a short structural chair claim used to anchor abstraction. Replace it if you have a different reference claim, then rerun the metric tests and retune `abstraction.k` and `abstraction.r0` if A is no longer below 0.2.
