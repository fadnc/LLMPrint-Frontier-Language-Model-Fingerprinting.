# Next Kaggle submission

| Release | Notebook version | Submission | Public score |
|---|---:|---:|---:|
| V1 | Historical | 59567909 | 0.348 |
| V2.2 A, CPU | 1 | 59600748 | 0.359 |
| V2.2 B, CPU | 1 | 59604234 | **0.398** |
| V2.2 C, CPU | 1 | 59605185 | 0.387 |
| V2.2 D, CPU | 1 | Awaiting quota and full-size verification | |

B remains the champion. The persisted deployment state records its exact notebook, all artifact hashes and dataset versions. D's private CPU notebook version 1 completed and wrote a validated example Parquet. Profiled stages took 47.42 seconds and peaked at 1.08 GiB RSS on the three-row input. On 120 identical sampled passages, the CPU and GPU produced 120 identical labels with a maximum absolute probability difference of 0.00212. The separate Kaggle CPU rehearsal exercises 4,000 and 6,000 official training passages, with full-size label agreement checked against the prior Kaggle GPU run.

The four-thread local CPU rehearsal validated 4,000 rows in 960.72 seconds and 6,000 rows in 1,241.42 seconds. Peak RSS was 1.57 GiB. Agreement with the Kaggle GPU run was 3,999 of 4,000 labels and 6,000 of 6,000 labels. The [CPU scalability table](cpu_scalability.csv) records each environment separately. The submission check requires both full-size CPU batches to validate within nine hours with at least 99% label agreement, alongside the 120-row probability check and successful Kaggle production example. It uses the completed local benchmark while the additional Kaggle rehearsal runs.

The competition permits five entries per day. Kaggle staff has described a midnight UTC reset, equivalent to 05:30 India Standard Time. The competition CLI reports the live remaining count without a reset timestamp, so the exact reset for this competition remains to be observed. The next expected boundary from the 2026-12-09 check is 2026-12-10 at 00:00 UTC. Live positive quota is required before the submission request. [Competition rules](https://www.kaggle.com/competitions/name-that-llm/rules) · [Kaggle staff reset explanation](https://www.kaggle.com/c/dunnhumbychallenge/forums/t/901/submission-when-does-the-clock-reset)

Run the quota check from the repository root. After CPU verification, the second command resumes the pinned D notebook, polls quota every five minutes in the foreground if needed, submits only with positive quota and monitors the resulting score. No background quota monitor is configured.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/kaggle_deploy.py --quota
.\.venv\Scripts\python.exe scripts/kaggle_cpu_results.py --remote
.\.venv\Scripts\python.exe scripts/kaggle_deploy.py --variant D --wait-for-quota
```

D goes first. Consider E after D has a definitive result and E's notebook execution, eligibility and remaining quota are verified. E does not enter the standard A–D rollout.

- [D production notebook](https://www.kaggle.com/code/fad1928/llmprint-v22-d-cpu)
- [D CPU rehearsal](https://www.kaggle.com/code/fad1928/llmprint-v22-d-cpu-rehearsal)
- [Deployment state](deployment_state.json)
