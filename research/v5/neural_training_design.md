# Neural training design

DistilRoBERTa is the inexpensive generic control. LUSR is the style-trained upper-block adaptation target. Inputs retain exact punctuation, formatting and case. Batches use dynamic padding, a 256-token cap and four physical examples with four-step accumulation. Masked mean pooling excludes padding. Adapted models use a fixed three-epoch budget and restore the checkpoint with the best inner grouped development BA. Exact-class labels remain in the repository's fixed 18-class order.

Rank-8 adapters modify query and value projections in the last three native RoBERTa blocks. There is also a control that unfreezes one final layer. Mixed precision starts with a smaller loss scale after the initial sanity run showed skipped updates.

The prompt-paired arm keeps two prompts and two exact models in each four-example microbatch. The primary label is sampled across the full taxonomy. A sibling from the same provider supplies the hard negative where available. Each positive compares the same class across prompts. The exact-model loss is always present. Auxiliary provider weight is 0.2 and the supervised contrastive weight is 0.10 at temperature 0.15. Compare against the same paired sampler without auxiliary losses before attributing any effect to the objective. Provider logits are never used for hard inference routing.

The first stage uses one outer fold as exploratory screening. Any candidate expanded beyond that stage must use the predetermined held-topic and grouped protocol. Pilot estimates are not five-fold accuracy.
