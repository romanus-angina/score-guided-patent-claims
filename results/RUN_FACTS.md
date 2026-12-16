# Run facts outside the analysis tables

`NUMBERS.md` and `numbers.json` are the statistical source. These wall-clock facts are not in those files.

- Run id: full. Iterations: 30. Concurrency: 8.
- Preflight elapsed 50.0s.
- Main run elapsed 22.8 min.
- Judge elapsed 3.9 min. The concurrency sweep from the earlier run was kept.
- Pipeline wall clock 27.5 min. This does not double-count the overlapping judge and sweep.
- Finished patents: 29. computing 10, telecom 10, mechanical 9.
- Unfinished patents: 14902940 (mechanical).
- The judged score-guided claim is the best-U claim. There is no final-versus-best-U judge pair. Coverage compares each condition with filed Claim 1.
- Manual rank columns are empty. Do not report human agreement.
- Disclosure graphs and initial claims were copied from the earlier 20-iteration run when they already existed.
