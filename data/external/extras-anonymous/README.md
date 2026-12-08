# Name That LLM – 13k API Responses with Provenance

This independently collected dataset contains 13,141 distinct responses to 1,997 prompts from the 18 models in the [Name That LLM competition](https://www.kaggle.com/competitions/name-that-llm). Multiple models answered the same prompts. Some models answered a prompt at several reasoning settings.

## Files

- **train.csv** contains all 13,141 answers. Its first four columns are `id`, `prompt_id`, `text` and `model`. Each row also includes its original prompt and system prompt, source, requested and returned model identifiers, reasoning setting and historical research role.
- **train_competition_format.csv** contains the same responses in the competition's exact four-column format.
- **provenance.csv** gives collection details by response `id`. **prompts.csv** gives the original request and related prompt group by `prompt_id`.
- **community_responses.xlsx** contains the four-column training data, provenance and prompts as three worksheets.

## Model attribution

Use `text` as input and `model` as the target when evaluating authorship classifiers. Source and route fields reveal the generating model. Split by `ancestry_group_id` to keep related requests together. There are 1,687 such groups. Class sizes range from 82 to 1,811 answers. A total of 4,698 answers previously belonged to development, audit or replay sets and are included in this public collection.

The source fields distinguish the API used from the provider serving the response. Routes include the OpenAI and Moonshot APIs, OpenRouter with Anthropic, Google Vertex AI or Google AI Studio, the Google Gemini Developer API and Alibaba Model Studio. For 628 Claude responses, a third-party gateway reported AWS Bedrock as its upstream. The table records that claim and its evidence level.

## License and attribution

This dataset is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). When using it, credit the Kaggle publisher `alisheryusufov`, link to the dataset and license, and identify changes. Some prompt templates incorporate lexical labels from Princeton WordNet 3.0. The original attribution and terms accompany the download in `WORDNET_LICENSE.txt`.
