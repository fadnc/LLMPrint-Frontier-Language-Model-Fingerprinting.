"""Competition taxonomy in brief order, grouped by provider.

Use MODEL_LABELS as the class order when exchanging prediction arrays.
"""

MODEL_TO_PROVIDER: dict[str, str] = {
    "gpt-5.5": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "claude-fable-5": "Anthropic",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "qwen3.8-max": "Qwen",
    "glm-5.3": "ZAI",
    "glm-5.3-flash": "ZAI",
    "kimi-k3": "Moonshot AI",
}
MODEL_LABELS: tuple[str, ...] = tuple(MODEL_TO_PROVIDER)
PROVIDERS: tuple[str, ...] = tuple(dict.fromkeys(MODEL_TO_PROVIDER.values()))
NUM_CLASSES: int = len(MODEL_LABELS)
TRAIN_COLUMNS: tuple[str, ...] = ("id", "prompt_id", "text", "model")
TEST_COLUMNS: tuple[str, ...] = ("id", "text")
DEFAULT_SEED: int = 42
SUBMISSION_FILENAME: str = "submission.parquet"
