# Next Kaggle submission

| Release | Notebook version | Submission | Public score |
|---|---:|---:|---:|
| V1 | Historical | 59567909 | 0.348 |
| V2.2 A, CPU | 1 | 59600748 | 0.359 |
| V2.2 B, CPU | 1 | 59604234 | **0.398** |
| V2.2 C, CPU | 1 | 59605185 | 0.387 |
| V2.2 D, CPU | 1 | Awaiting quota and full-size verification | |

B remains the champion. The persisted deployment state records its exact notebook, all artifact hashes and dataset versions. D's private CPU notebook version 1 completed and wrote a validated example Parquet. Profiled stages took 47.42 seconds and peaked at 1.08 GiB RSS on the three-row input. On 120 identical sampled passages, the CPU and GPU produced 120 identical labels with a maximum absolute probability difference of 0.00212. The separate Kaggle CPU rehearsal exercises 4,000 and 6,000 official training passages, with full-size label agreement checked against the prior Kaggle GPU run.

The four-thread local CPU rehearsal validated 4,000 rows in 960.72 seconds and 6,000 rows in 1,241.42 seconds. Peak RSS was 1.57 GiB. The two-thread Kaggle CPU rehearsal also passed, with 1,537.50 and 2,234.46 seconds respectively and 1.79 GiB peak RSS. Both CPU environments matched 3,999 of 4,000 and 6,000 of 6,000 GPU labels. [CPU scalability table](cpu_scalability.csv)

The competition permits five entries per day. Kaggle staff has described a midnight UTC reset, equivalent to 05:30 India Standard Time. The competition CLI reports the live remaining count without a reset timestamp, so the exact reset for this competition remains to be observed. The next expected boundary from the 2026-12-09 check is 2026-12-10 at 00:00 UTC. Live positive quota is required before the submission request. [Competition rules](https://www.kaggle.com/competitions/name-that-llm/rules) · [Kaggle staff reset explanation](https://www.kaggle.com/c/dunnhumbychallenge/forums/t/901/submission-when-does-the-clock-reset)

The authorized local worker begins the live quota check at 05:30 IST on December 10 and retries every five minutes if the quota has yet to reset. It submits the pinned D notebook only with positive quota, then checks again for the pinned E notebook after D returns a public score. A D failure stops the rollout for diagnosis. The worker needs the workstation to remain online and refreshes the deployment report when it exits. The following commands can be used from the repository root after the worker has stopped.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/kaggle_deploy.py --quota
.\.venv\Scripts\python.exe scripts/kaggle_cpu_results.py --remote
.\.venv\Scripts\python.exe scripts/kaggle_deploy.py --submit-prepared-de --not-before 2026-12-10T05:30:00+05:30
```

D goes first. Consider E after D has a definitive result and E's notebook execution, eligibility and remaining quota are verified. E does not enter the standard A–D rollout.

- [D production notebook](https://www.kaggle.com/code/fad1928/llmprint-v22-d-cpu)
- [D CPU rehearsal](https://www.kaggle.com/code/fad1928/llmprint-v22-d-cpu-rehearsal)
- [Deployment state](deployment_state.json)
