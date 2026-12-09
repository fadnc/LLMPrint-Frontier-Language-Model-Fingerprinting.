# Runtime and hidden-test root-cause isolation

## Kaggle evidence

The supplied V2.1 timings give 842.46 seconds inside inference and 1.86 seconds in LUSR's reported loop, leaving **840.60 seconds outside that loop**. The log shows 842.1 seconds from “Loaded offline recipe” to the LUSR summary and approximately 0.3 seconds after the LUSR summary to result validation. If the attached code preserved the original call order, the long interval occurred before the encoder finished, and the post-encoder lexical classification, aggregation, reranking and Parquet write were collectively short for three rows. V2.1 source identity is unverified, so this ordering is a conditional interpretation. Separately, compatibility refitting took approximately 127 seconds before the “Loaded” message. It was outside the reported 842.46-second inference interval.

## Reproduced blind spot

In the archived V2 implementation, LUSR starts its own stopwatch after importing Torch and Transformers, resolving their lazy Auto classes, loading the tokenizer and weights, and moving the model onto its device. A local cold-path trace of three rows kept the original stage order and split these operations. It took **78.21 s** total, including **59.16 s** for the Transformers import, **9.14 s** for checkpoint loading, **4.64 s** for the Torch import, **2.94 s** for resolving Auto classes, **0.68 s** for transfer, **0.21 s** for tokenizer loading and **0.86 s** for the encode loop. Most of the locally observed delay occurred before actual encoding. The full Kaggle delay magnitude was not reproduced. Low CPU time relative to wall time in the local import is compatible with host waiting or contention, but neither Kaggle thread oversubscription nor slow mounted storage was demonstrated.

## Confirmed deployment defects and remaining hypotheses

- The encoder timer omitted cold initialization, and the old loader recreated the encoder on every call. The new diagnostics separately time imports, class resolution, checkpoint I/O, transfer, warm encoding, lexical transforms and classification, graph construction, reranking and Parquet readback.
- The old exact environment check could trigger an unneeded full refit on any tracked dependency version difference. Production now selects a prebuilt matching sklearn slot. Neither official train.csv nor cached training embeddings are required to predict.
- Recursive discovery and unpinned Python imports permitted stale release selection. Exact paths and checksums now identify the source and fitted objects.
- The original reranker already queried all rows from bounded similarity blocks. That semantic is preserved. A hidden batch might still expose an input, dependency, accelerator, memory, or runtime constraint absent during the interactive save. The hidden traceback is unavailable.

The saved notebook's debugger, mistune, and nbconvert output confirms successful interactive export. It gives no traceback for the separate hidden scoring process. Hidden-test repair remains unverified.

## Controlled thread comparison

Each setting ran in a fresh process. The warm 1,000-row Variant D times for 1, 2, and 4 requested threads were 12.00, 12.47, and 12.04 seconds. The maximum process thread counts were 13, 20, and 31. The corresponding GPU encoding times were 4.92, 4.91, and 4.87 seconds. This single local trial per setting showed little throughput benefit from increasing the thread count. The notebooks use a two-thread limit and one Torch inter-op thread. These measurements do not establish whether the Kaggle scoring process suffered from thread oversubscription. [Benchmark data](thread_benchmark.csv)
