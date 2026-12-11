import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# Tests must never call a real LLM provider.
for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY", "LLM_PROVIDER"):
    os.environ.pop(var, None)


@pytest.fixture(scope="session")
def model():
    from app import model_store

    return model_store.load_or_train("artifacts/model.joblib", "tickets.csv")
