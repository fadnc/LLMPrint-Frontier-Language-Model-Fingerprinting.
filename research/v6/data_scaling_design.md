# Claude data-scaling design

The first comparison holds the V5 64-unit GELU specialist, pinned official representations and 30% conditional fusion fixed. It compares V5's original external set with nested screen-passed V6 subsets of 5,000, 10,000, 15,000 and 21,005 passages. Ancestry interleaving prioritizes coverage before taking intensively sampled prompt groups. Reweighting arms use the same 10,000-passage subset and an equal bootstrap draw count. Inverse group frequency defines class, source, prompt and source-by-class sampling.

The factorial compares the V5 data and a larger external corpus with final features or concatenated layer 6 and 12 masked means. The single forward pass for the latter uses FP16, so the factorial representation effect also includes any discrepancy between the V5 feature cache and the V6 extraction configuration. External pretraining plus official adaptation uses a fresh optimizer for the adaptation stage. Keep the locked publisher separate throughout selection.

Source-held-out development excludes every ancestry found in the held source from its training supplement. It measures transfer within the five admitted Claude labels. Original and alternate official validation environments reuse the same official corpus.
