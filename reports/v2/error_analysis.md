# Errors for rerank_extended_geometric_strength3

Provider accuracy was 74.18%. Top-2, top-3 and top-5 accuracy were 65.73%, 76.70% and 88.63%.

## Lowest class recall

- glm-5.3 recall was 20.00%.
- claude-fable-5 recall was 21.48%.
- glm-5.3-flash recall was 22.67%.
- gpt-5.6-sol recall was 25.33%.

## Most frequent directed confusions

- gemini-3.7-flash → gemini-3.8-flash in 47 passages.
- gemini-3.8-flash → gemini-3.7-flash in 45 passages.
- glm-5.3-flash → glm-5.3 in 33 passages.
- gpt-5.6-sol → gpt-5.6-luna in 29 passages.
- glm-5.3 → glm-5.3-flash in 27 passages.
- glm-5.3 → claude-fable-5 in 27 passages.
- gpt-5.6-terra → gpt-5.6-luna in 26 passages.
- gemini-3.7-flash → gemini-3.6-flash in 26 passages.

## Length bands

- (0.0, 75.0] words, 917 rows, balanced accuracy 38.51%.
- (75.0, 125.0] words, 756 rows, balanced accuracy 45.49%.
- (125.0, 175.0] words, 526 rows, balanced accuracy 53.97%.
- (175.0, inf] words, 500 rows, balanced accuracy 52.11%.
