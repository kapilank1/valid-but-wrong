"""Shared fixtures. SMAP/MSL isn't committed (scripts/fetch_smap.py downloads it), so tests get a synthetic stand-in."""

import os
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

from vbw.sources import registry, spacecraft

# Property tests: the default profile is small and deterministic (the same examples every run). For a longer, random
# search: HYPOTHESIS_PROFILE=thorough uv run python -m pytest tests/test_properties.py
_quiet = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
settings.register_profile("ci", max_examples=60, derandomize=True, database=None, **_quiet)
settings.register_profile("thorough", max_examples=3000, **_quiet)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

# chan_id, dataset, labeled [start, end] ranges in file order, classes, length. Same layout and the same quirks as the
# real labeled_anomalies.csv: ranges out of order (P-1), a duplicated row (P-2), and a channel with no row (T-10).
_ROWS = [
    ("P-1", "SMAP", [[2149, 2349], [4536, 4844], [3539, 3779]], "[contextual, contextual, contextual]", 8505),
    ("A-1", "SMAP", [[4690, 4774]], "[point]", 8640),
    ("D-5", "SMAP", [[300, 420]], "[point]", 1000),
    ("E-7", "SMAP", [[310, 410]], "[point]", 1000),
    ("T-3", "SMAP", [[100, 180], [600, 660]], "[point, point]", 1000),
    ("P-2", "SMAP", [[5350, 6575]], "[point]", 8209),
    ("P-2", "SMAP", [[1, 2]], "[contextual]", 8209),
    ("M-7", "MSL", [[200, 260]], "[point]", 1000),
    ("F-5", "MSL", [[500, 520]], "[contextual]", 1000),
    ("P-11", "MSL", [[700, 800]], "[point]", 1000),
    ("T-9", "MSL", [[780, 810], [890, 980]], "[point, contextual]", 1096),
]
_UNLABELED = ("T-10", "MSL", 500)


def write_synthetic_smap_msl(root: Path) -> Path:
    """A tiny dataset in the real one's on-disk layout. Values are seeded noise, not NASA data."""
    rng = np.random.default_rng(0)
    lines = ["chan_id,spacecraft,anomaly_sequences,class,num_values"]
    lines += [f'{chan},{sc},"{seqs}","{classes}",{n}' for chan, sc, seqs, classes, n in _ROWS]
    (root / "labeled_anomalies.csv").write_text("\n".join(lines) + "\n")
    for split in ("train", "test"):
        (root / split).mkdir()
        for chan, sc, n in {(r[0], r[1], r[4]) for r in _ROWS} | {_UNLABELED}:
            array = np.zeros((n if split == "test" else n // 2, spacecraft.COLUMNS_BY_DATASET[sc.lower()]), np.float32)
            array[:, 0] = np.clip(rng.normal(0.0, 0.1, len(array)), -1.0, 1.0)
            np.save(root / split / f"{chan}.npy", array)
    return root


@pytest.fixture(scope="module", params=["synthetic", "real"])
def smap_msl(request, tmp_path_factory):
    """Run a module's tests against the synthetic dataset, and against the real one too when it is downloaded."""
    real = spacecraft.smap_msl_dir()
    if request.param == "real" and not (real / "labeled_anomalies.csv").exists():
        pytest.skip("SMAP/MSL not downloaded (scripts/fetch_smap.py); covered by the synthetic run")
    root = real if request.param == "real" else write_synthetic_smap_msl(tmp_path_factory.mktemp("smap_msl"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(spacecraft, "smap_msl_dir", lambda: root)
        mp.setattr(registry, "smap_msl_dir", lambda: root)
        spacecraft.channel_labels.cache_clear()
        yield root
    spacecraft.channel_labels.cache_clear()
