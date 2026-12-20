"""Point every private path at a throw-away directory before miscomm is imported."""
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="miscomm-test-"))
os.environ["DSA210_PRIVATE_DIR"] = str(_TMP)
os.environ["DSA210_RAW_SNAPSHOT"] = str(Path(__file__).parent / "fixtures" / "raw")

import pytest  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    return FIXTURES
