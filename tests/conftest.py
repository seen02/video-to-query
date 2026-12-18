from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage2_checklist.judge import ChecklistJudge
from src.stage3_db.models import get_engine, init_db_and_seed


@pytest.fixture(scope="session")
def db_engine():
    engine = get_engine("sqlite:///:memory:")
    init_db_and_seed(engine)
    return engine


@pytest.fixture(scope="session")
def judge():
    return ChecklistJudge(preload=True)
