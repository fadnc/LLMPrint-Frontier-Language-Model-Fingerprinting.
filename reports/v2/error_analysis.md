# Errors for rerank_combined_geometric_strength3

Provider accuracy was 72.58%. Top-2, top-3 and top-5 accuracy were 63.06%, 75.62% and 88.07%.

## Lowest class recall

- glm-5.3 recall was 20.00%.
- gpt-5.6-sol recall was 22.67%.
- glm-5.3-flash recall was 23.33%.
- claude-fable-5 recall was 25.50%.

## Most frequent directed confusions

- gemini-3.8-flash → gemini-3.7-flash in 47 passages.
- gemini-3.7-flash → gemini-3.8-flash in 44 passages.
- glm-5.3-flash → glm-5.3 in 29 passages.
- gemini-3.7-flash → gemini-3.6-flash in 29 passages.
- gpt-5.6-sol → gpt-5.6-luna in 28 passages.
- gemini-3.6-flash → gemini-3.8-flash in 28 passages.
- glm-5.3 → glm-5.3-flash in 27 passages.
- glm-5.3 → claude-fable-5 in 26 passages.

## Length bands

- (0.0, 75.0] words, 917 rows, balanced accuracy 37.17%.
- (75.0, 125.0] words, 756 rows, balanced accuracy 43.30%.
- (125.0, 175.0] words, 526 rows, balanced accuracy 52.25%.
- (175.0, inf] words, 500 rows, balanced accuracy 48.17%.
