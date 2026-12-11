"""Pin the declared channel units to the scale the data is actually stored in.

Heart rate (channel 5) is stored as beats/second, not bpm (see issue #102).
"""

import importlib.util
from pathlib import Path

from data.processing.hf_config import CHANNEL_NAMES, CHANNEL_UNITS, N_CHANNELS

REPO_ROOT = Path(__file__).resolve().parents[1]
HR_CHANNEL = 5


def _load_xgboost_constants():
    """Load the constants module by path so the test does not need xgboost installed."""
    path = REPO_ROOT / "src/downstream_evaluation/models/xgboost/constants.py"
    spec = importlib.util.spec_from_file_location("_xgb_constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_unit_per_channel():
    """Every channel has exactly one declared unit."""
    assert len(CHANNEL_UNITS) == N_CHANNELS


def test_heart_rate_unit_is_stored_scale():
    """Heart rate is declared in beats/sec, the scale it is stored in."""
    assert CHANNEL_NAMES[HR_CHANNEL] == "hk_watch:HKQuantityTypeIdentifierHeartRate"
    assert CHANNEL_UNITS[HR_CHANNEL] == "beats/sec"


def test_heart_rate_unit_matches_xgboost_constants():
    """hf_config and the xgboost channel table agree on the heart-rate unit."""
    constants = _load_xgboost_constants()
    assert constants.WATCH_HR == HR_CHANNEL
    assert constants.CHANNEL_INFO[HR_CHANNEL]["unit"].startswith(CHANNEL_UNITS[HR_CHANNEL])


def test_imputation_readme_channel_table_uses_stored_scale():
    """The imputation README channel table does not label heart rate as bpm."""
    readme = (REPO_ROOT / "src/imputation_evaluation/README.md").read_text()
    row = next(line for line in readme.splitlines() if line.startswith("| 5 | `watch_hr`"))
    unit = row.split("|")[4].strip()
    assert unit.startswith("beats/sec")
