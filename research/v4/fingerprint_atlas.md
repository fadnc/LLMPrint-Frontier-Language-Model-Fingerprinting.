# V4 fingerprint atlas

These are exploratory training-corpus associations. Eta-squared measures the fraction of feature variance between observed groups and is sensitive to group counts. Related feature names can measure the same underlying behavior. The atlas does not establish universal fingerprints or causal style effects.

| Feature | Exact-model variance share | Provider variance share | Interpretation to test |
|---|---:|---:|---|
| Em-dash punctuation rate | 0.374 | 0.358 | Strong observed provider separation with likely overlap between related models |
| Em-dash count | 0.369 | 0.354 | Sensitive to both frequency and passage length |
| Straight apostrophe count | 0.260 | 0.241 | Quote normalization and API generation format are confounders |
| Unicode punctuation fraction | 0.247 | See CSV | Broad formatting proxy that may change across sources |
| Mean word length | See CSV | See CSV | Topic-cluster variance share is about 0.181 |

Prompt dependence is also substantial. Function-word features involving "your" have prompt variance share near 0.59, and several number-word features are higher. This limits interpretations of punctuation or function words as stable author signals. Raw labels, IDs, source names and prompt IDs do not enter the classifier inputs.

B's largest confusion is between Gemini 3.8 Flash and Gemini 3.7 Flash, with 51 errors in one direction and 48 in the reverse. Other large within-provider errors include GPT Terra predicted as Luna (32) and GLM Flash predicted as GLM (30). B's provider-level accuracy is 75.58% versus 40.23% exact balanced accuracy. Conditional specialists are a plausible direction, but provider confidence limits the upside of hard routing.

- [Feature associations](../../reports/v4/feature_stability.csv)
- [Historical confusion counts](../../reports/v4/confusion_matrices.csv)
