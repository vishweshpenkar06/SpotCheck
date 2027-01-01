import json

import pytest

from spotcheck.utils.results import REQUIRED_META, validate_meta, write_result


def _meta():
    return {
        "run_id": "E1_M1_D1_val_seed42_x",
        "experiment": "E1",
        "model": "M1",
        "dataset": "D1",
        "split": "val",
        "split_hash": "sha256:abc",
        "seed": 42,
        "config_hash": "sha256:cfg",
        "commit": "abc1234",
        "timestamp": "2026-01-01T00:00:00Z",
        "command": "make baselines",
    }


def test_valid_meta():
    assert validate_meta(_meta()) == []


def test_missing_fields_detected():
    m = _meta()
    for k in REQUIRED_META:
        mm = dict(m)
        mm.pop(k)
        assert any(k in e for e in validate_meta(mm))


def test_write_result(tmp_path):
    with pytest.raises(ValueError):
        write_result(tmp_path / "bad.json", {"meta": {"experiment": "E1"}})
    p = tmp_path / "ok.json"
    write_result(p, {"meta": _meta(), "metrics": {"top1": 0.5}})
    j = json.loads(p.read_text())
    assert j["schema_version"] == 1
    assert j["metrics"]["top1"] == 0.5
