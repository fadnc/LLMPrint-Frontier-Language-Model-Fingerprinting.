# Dataset

The extra dataset, *Name That LLM – 13k API Responses with Provenance*, is in `data/external/extras-anonymous/`. It includes the full training CSV, a four-column export of the same responses, prompt and provenance tables, and an Excel workbook. It is reserved for later experiments after eligibility and cross-source overlap checks. [Bundled dataset README](../data/external/extras-anonymous/README.md)

The official competition files are in `data/raw/`. The local headers and Parquet schema were verified during setup.

| File | Columns |
| --- | --- |
| `train.csv` | `id`, `prompt_id`, `text`, `model` |
| `test.csv` | `id`, `text` |
| `sample_submission.parquet` | `id`, `model` |

Use `kagglehub.competition_download("name-that-llm")` with an authenticated Kaggle account that has accepted the competition rules. Copy the downloaded competition files into `data/raw/`. [KaggleHub authentication](https://github.com/Kaggle/kagglehub#authenticate)
