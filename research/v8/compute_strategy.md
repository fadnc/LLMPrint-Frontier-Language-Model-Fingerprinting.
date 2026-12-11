# V8 compute strategy

## Verified hardware budget

- Kaggle GPU quota queried 2026-12-12: 16.06 hours remaining out of 30 hours.
- V7 measured 4,000-row end-to-end runtime: 1,329.59 seconds on 2x Tesla T4.
- V7 measured peak host RSS: 22.69 GiB. The 8B stage reserved approximately
  15.4 GiB on a 15.64 GiB device, leaving little headroom.
- Encoder weights are attached from Kaggle and loaded sequentially. The first
  diagnostic measures cold load, warm inference, process RSS and CUDA peak
  allocation/reservation on actual Kaggle hardware.

## Execution order

1. Run ModernBERT and DeBERTa independently, sequentially, on the visible test
   row and label-free batches of 3, 100, 500, 1,000, 2,699, 4,000 and 6,000
   passages assembled from legitimate official text. These are runtime-only
   tests, not accuracy measurements.
2. If both models execute correctly and within memory, build V8-A by extending
   V7's inference with the two readers, retaining explicit class alignment.
3. Measure the complete 4,000-row run and full submission readback before any
   competition submission.

The diagnostic has no internet and does not train, use labels for prediction,
or write a competition submission. No assumptions are made that GPU count
implies pooled memory.
