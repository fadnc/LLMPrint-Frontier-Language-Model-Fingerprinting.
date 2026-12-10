# LLMPrint Kaggle automation

Run from the repository root with the project environment and official Kaggle CLI available. The runner checks the configured account and reads the release and attachment matrix from `configs/kaggle/deployment.json`. The authenticated CLI must be configured outside the repository.

```powershell
$env:PYTHONPATH = "src"
python scripts/kaggle_deploy.py --release v2_2 --dry-run
python scripts/kaggle_deploy.py --release v2_2 --all
python scripts/kaggle_deploy.py --status
```

Rerun the same command to resume. `--diagnostic` stops after remote diagnostic validation. `--variant A` caps progression at A. The code competition call pins the completed kernel version and names its generated `submission.parquet`.

When B is still queued on GPU, `--cpu-b --variant B` can create a separate private CPU notebook using the same pinned artifacts. Stop the previous local runner first. The command preserves the GPU notebook in state and refuses the switch after B enters submission.

The runner uses private, offline notebooks and validates remote artifact bytes before launching them. Kernel IDs, versions and submission states go to `reports/kaggle/deployment_state.json`. A pending push without an identified version requires reconciliation. A pending submission is reconciled by its unique description before any possible resubmission. A failed run stops progression. Keep the state file when restarting and use a distinct, verified notebook version for an evidence-backed repair.

Run `python scripts/report_kaggle_deployment.py` to refresh the Markdown report and CSV registries from saved state. Raw notebook logs and downloaded outputs are kept under `artifacts/v2_2/kaggle_deploy/outputs`. Use one runner per deployment so both processes cannot submit the same variant.

The official CLI workflow is documented in [Kaggle code competition submissions](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md) and [Kaggle kernel operations](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## V4 independent release

V4 notebook version 1 uses four private, version-1 datasets: lexical, neural, V4 independent, and the fitted Claude specialist. Exact dataset slugs, manifest hashes, notebook versions, and submission ID are in the [V4 execution manifest](../reports/v4/execution_manifest.json). Both notebooks run on CPU with internet disabled. The ordinary diagnostic checks the example and 100 passages sampled from the mounted official training CSV, with labels omitted from inference inputs. The competition entry is the pinned production notebook.

Run the monitor only if the original local runner has stopped. It requires a saved submission ID and only polls the existing entry.

```powershell
$env:PYTHONPATH = "src"
python scripts/kaggle_deploy_v4.py --monitor-only
```

The offline rehearsal uses the same official text sample and generated IDs on either accelerator. Its outputs are saved under `artifacts/v4/benchmarks`.

```powershell
python scripts/v4_benchmark.py gpu
python scripts/v4_benchmark.py cpu --full-size
```
