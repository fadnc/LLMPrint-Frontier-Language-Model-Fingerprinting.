# V5 frozen baseline

V5 verified 69 payload files against four Kaggle manifest pins (42 lexical, 14 neural, 11 V4 and two Claude). The official train hash and all 18 classes match V4. The five historical folds have zero prompt overlap and full held-fold class coverage. Archived B, B+LUAR and B+Claude probabilities were joined against official IDs and folds. We verified that the Claude branch keeps B's Claude-family mass and all other probabilities unchanged. Reconstructing the final arithmetic fusion produced 42.04% balanced accuracy and 41.39% macro F1, versus 40.23% and 39.72% for B. The paired original-fold gain remains +0.70 to +3.00 points. The portable replay output is recorded by SHA-256.

V4's prior full CPU/GPU parity had 4,000 of 4,000 matching labels and three-row CPU reversal/singleton probability agreement within 2.09e-7. The V5 replay verifies its pinned inputs without rebuilding production weights. Submission 59639863 scored 0.401 and is the frozen production champion. Live quota was zero on the first V5 check.

[Checksums and metrics](execution_manifest.json) [Pinned V4 runtime checks](../v4/final_report.md)
