import os

# Keep tests fast and offline: classical operations and rule-based planning only.
os.environ["AURA_DEEP_MODELS"] = "0"
os.environ.pop("OPENAI_API_KEY", None)
