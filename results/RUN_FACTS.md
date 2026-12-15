# Run facts outside the analysis tables

`NUMBERS.md` and `numbers.json` are the statistical source. These wall-clock facts are not in those files.

- Preflight: patent 14992308, 3 iterations, concurrency 1. 27.6 seconds per iteration. Projected main run at 20 iterations and concurrency 8 was 34.5 minutes, under the 45-minute cap, so max_iters stayed 20.
- Scoring used a process pool of 8 workers, one per core. Warmup was 16.7 seconds and is not included in the preflight rate.
- Main run: 30 patents queued interleaved by domain (computing, telecom, mechanical), concurrency 8, max_iters 20. Elapsed 16.8 minutes.
- Finished patents: 27. Computing 10, telecom 10, mechanical 7. Patents 15005405, 14902940, and 15009068 stopped because the disclosure-graph JSON could not be repaired.
- After the main run, the judge (semaphore 4) and the concurrency sweep ran at the same time. Judge elapsed 3.8 minutes. Sweep elapsed 3.3 minutes.
- Whole pipeline wall clock was 22.5 minutes. Adding the printed phase times counts the overlapping judge and sweep twice and gives 25.2 minutes.
- The judged score-guided claim is the best-U claim. There is no final-versus-best-U judge pair. Coverage compares each condition with filed Claim 1.
- Manual rank columns are empty. Do not report human agreement.
- Analyze reports cost for run id `main` only (generator calls plus judge calls): about $3.27 OpenAI and $1.45 Anthropic. Preflight and the concurrency sweep are extra OpenAI calls and are not in that figure.
