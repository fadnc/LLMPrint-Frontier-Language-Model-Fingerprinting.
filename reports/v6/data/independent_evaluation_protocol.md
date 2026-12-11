# V6 independent evaluation protocol

The independent evaluation split is conditional on the five Claude labels. Reserve the entire Seyit source and all overlapping detected prompt ancestries before sampling. Select up to 60 complete Claude prompt groups with seed 611. Never use the remainder of the source for tuning. The fixed V5 Claude and OpenAI cohorts remain historical reporting cohorts and are screened out of V6 training.

Use the original 150 official prompt groups, historical V5 cohorts, and publicly available prompt reconstructions as protected references. Reject exact response overlaps, duplicate labels that conflict, flagged official-prompt replays, and groups linked by known prompt keys or normalized prompt text. A sparse character four-gram screen compares candidate prompt and response text to protected references. Keep original text, punctuation and whitespace in exports.

Exact-overlap gates are deterministic. Near-duplicate detection is threshold- and retrieval-dependent. Prompt reconstructions are incomplete evidence about true ancestry. A score from this conditional cohort cannot establish full 18-class performance. No evaluation scores are produced during acquisition.
