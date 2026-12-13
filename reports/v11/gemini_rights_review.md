# V11 Gemini training-use rights review

## Decision

The 381 publisher-attested Gemini passages have strong dataset-level identity and route evidence and the source declares CC BY 4.0. That does **not** resolve the provider's output-use terms. External-only and pooled results in this V11 report were produced for a limited exploratory comparison based on the previous V6 source audit. They are now quarantined from candidate qualification, deployment, and future training pending a source-time terms determination or written permission. Do not rerun or reuse those external-trained models/predictions as a candidate before this blocker is resolved.

## Evidence reviewed

- The current Google Terms of Service list “using AI-generated content from our services to develop machine learning models or related AI technology” as a prohibited use ([Google Terms, section “Don’t abuse our services”](https://policies.google.com/terms?hl=en-US)).
- Gemini API Additional Terms effective March 23, 2026 prohibit using the services to develop models that compete with Gemini API or Google AI Studio ([Gemini API Additional Terms](https://aistudio.google.com/docs/terms)). Their precise interaction with the general Google terms, the source's generation dates, and this specialized attribution task has not been authoritatively determined here.
- The source's CC BY 4.0 license grants rights from the dataset publisher to the extent the publisher holds them; it does not itself grant Google's rights or supersede provider terms.
- The existing V6 licensing audit admitted selected direct-route examples but did not record a written Google permission or determine the exact terms applicable to each generation timestamp. Therefore, V11 treats the training-use question as unresolved rather than inheriting the V6 “admitted” status as a legal conclusion.

## Affected V11 results

Official-only four-way and three-way Gemini models use official competition examples and are unaffected by this external-content restriction. External-only and equal-class/source pooled training used all 381 external Gemini rows. These runs were made before the current terms review, relying on the prior V6 “admitted” status; the terms review should have preceded fitting. The runs are retained only as historical exploratory observations. Their numbers must not be used to select or submit a candidate. The CSV labels these arms as quarantined, and future experiment runs disable external-content training by default.

## Required before reuse

1. Recover exact generation timestamps, Google service and account/service tier for these rows.
2. Determine the terms applicable at the relevant times and whether the intended attribution classifier is within any restricted scope.
3. Obtain written provider permission or another authoritative basis if needed.
4. Update the source-level audit before any further training or deployment use.

This is a risk-screening record, not legal advice.
