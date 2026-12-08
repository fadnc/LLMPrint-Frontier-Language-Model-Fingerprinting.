# Verify the offline V2 submission

Extract `artifacts/v2/submissions/llmprint_v2_kaggle.zip` into a private Kaggle input. Attach that input, attach the official Name That LLM competition data, and import `kaggle/submission_v2.ipynb`. Use a GPU accelerator when available and disable internet. The notebook writes `/kaggle/working/submission.parquet` and round-trip validates every row and class.

The release contains a trusted fitted bundle, the pinned LUSR safetensors and tokenizer, cached official-training embeddings, Python source, and an explicit versioned recipe. If the active serialization dependencies differ from the fitted bundle’s versions, the notebook refits offline with those active versions before any Joblib deserialization. This uses the official train.csv and the attached cache with checked ID order. A local scikit-learn 1.6.1 rehearsal refitted the 1.7.1 recipe and reproduced all three labels. The LUSR encoder runs using installed PyTorch and Transformers. CUDA speeds the encoder and CPU is supported.

Topic reranking needs the complete test batch. Internal sparse graph computation and encoder batches limit peak memory while preserving row order. The notebook discovers the official competition path, with local paths for rehearsal. The local example predictions and 4,000-passage stress test do not measure hidden accuracy or establish Kaggle scoring-environment compatibility.

The V1 offline bundle and V1 notebook remain available as a fallback. The release workflow performs no service upload or submission.
