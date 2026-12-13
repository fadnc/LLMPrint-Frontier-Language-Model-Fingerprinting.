# V9-C evaluation recovery

The authenticated V9-C competition result is 0.605 (submission 59795450), but its
production artifact set does not provide verified, row-aligned out-of-fold
probabilities or fold-specific training exclusions. The public execution confirms
that the hidden-input inference path ran, but it cannot be used as internal OOF.

V5 seed-42 OOF is available and aligns exactly to the official V12 feature rows and
group-fold manifest. It is used only as an explicitly historical comparator. V12
therefore reports same-fold Qwen results against V5; it does not report a V9-C fusion
score or assert that a V12 candidate improves V9-C.

Recovering V9 OOF would require fold-specific model/adapters and the original fold
manifest with proven validation exclusions. No such complete set was found in the
bounded V12 review. This remains unresolved.
