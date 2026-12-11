# Notebook execution graph

```mermaid
flowchart TD
    A[Cell 7 visible test detection] --> B{FAST_COMMIT}
    B -->|yes| C[placeholder submission]
    C --> D[Cells 37-39 char SVM preview and quote mask tests]
    B -->|no| E[Cells 8-10 artifact and mount checks]
    E --> F[Cell 11 offline wheel install and staging]
    F --> G[Cells 12-26 write inference modules]
    G --> H[Cells 27-30 reader stages]
    H --> I[Cell 32 S10 multi-reader stack]
    I --> J[Cell 33 GLM likelihood queue subprocess]
    J --> K[Cells 34-35 decision masks]
    K --> L[Cell 36 sibling residual and final refinement]
    L --> M[Cells 38-39 output validation and proof]
    A --> N[Cells 45-59 offline rendered figures]
```

Cells 0–6 and 40–44, 46, 48, 50, 52, 54, 56, 58, 60–63 describe research, results, figures, conclusions and credits. Cells 45, 47, 49, 51, 53, 55, 57 and 59 contain offline visualization source and embedded outputs. They are not imported by the scoring path. Cells 12–26 and 31/34/35 create Python modules.

FAST_COMMIT is active for an interactive test CSV shorter than 50 rows unless Kaggle sets KAGGLE_IS_COMPETITION_RERUN. The initial placeholder write is later replaced by the char SVM preview. The full scoring path runs only when the environment flag makes FAST_COMMIT false. Thus a completed three-row notebook execution is not evidence of reader or GLM execution.
