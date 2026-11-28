from pathlib import Path
import importlib.util
import pytest
from reliable_ovd_selector.support.features import FEATURES

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    # pytest creates basetemp itself, but requires its parent on a fresh checkout.
    if config.option.basetemp:
        Path(config.option.basetemp).parent.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def candidate():
    row = {k: 0.25 for k in FEATURES}
    row.update(
        image_id=1, candidate_id=0, bbox=[0.0, 0.0, 10.0, 10.0], label="cat", category_id=17, score=0.2, score_base=0.2
    )
    return row


def legacy(name):
    path = ROOT / "legacy/reference" / name
    if not path.is_file():
        raise FileNotFoundError(f"Required reference source missing: {path}")
    spec = importlib.util.spec_from_file_location("legacy_" + name.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
