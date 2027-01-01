"""The C++ parity tests are only as good as their inputs: the exported configs and golden files must match the Python
detector as it is now. (The C++ side is checked by CTest, edge/tests/test_detector.cpp.)"""

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import edge_golden  # noqa: E402
import export_edge_config  # noqa: E402

from vbw.schema import SCHEMAS_BY_NAME  # noqa: E402

SMALL_SETS = ("link_faults", "nan_mask", "time_jump", "timeline_switch", "overflow")


@pytest.mark.parametrize("name", export_edge_config.EDGE_SCHEMAS)
def test_exported_config_is_current(name):
    schema = SCHEMAS_BY_NAME[name]
    entries = export_edge_config.config_entries(schema, export_edge_config.CONFIG_DIR.resolve())
    committed = (export_edge_config.CONFIG_DIR / f"{name}.cfg").read_text(encoding="utf-8")
    assert committed == export_edge_config.render(schema, entries), "run scripts/export_edge_config.py --schema all"


@pytest.mark.parametrize("name", SMALL_SETS)
def test_golden_file_matches_the_current_python_detector(name):
    with (edge_golden.TESTDATA / f"golden_{name}.csv").open(newline="") as f:
        header, *golden = csv.reader(f)
    rows = edge_golden.score_packets([bytes.fromhex(r[-1]) for r in golden], "falcon9-ses-9")
    exact = [header.index(c) for c in ("l0_ok", "accepted", "alert", "sync_ok", "crc_ok", "seq_ok", "time_ok")]
    close = [header.index(c) for c in ("l1_score", "l2_score", "score")]
    assert len(rows) == len(golden)
    for new, old in zip(rows, golden):
        assert [new[i] for i in exact] == [old[i] for i in exact], f"t={old[0]}: run scripts/edge_golden.py"
        assert [float(new[i]) for i in close] == pytest.approx([float(old[i]) for i in close], abs=1e-6)
