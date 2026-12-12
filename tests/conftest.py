import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("LLM", "off")            # tests that need a model point it at the mock
for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ.pop(var, None)

from rental import store  # noqa: E402


@pytest.fixture(scope="session")
def conn():
    c = store.connect()
    try:
        store.check_index(c)
    except RuntimeError:
        store.ingest(c)
    yield c
    c.close()
