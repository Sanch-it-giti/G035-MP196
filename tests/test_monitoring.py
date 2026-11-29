"""Monitoring calculations and split/promotion rules need no original CSVs."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.fare_monitor.psi import calculate_psi
from src.fare_monitor.run import _read_csv, should_promote, split_later_by_date


def test_psi_is_zero_for_identical_populations_and_positive_for_shift():
    values = pd.Series(range(100))
    assert calculate_psi(values, values) == pytest.approx(0.0)
    assert calculate_psi(values, values + 100) > 0


def test_psi_handles_tied_and_missing_values():
    reference = pd.Series([1, 1, 1, np.nan, 2, 2])
    current = pd.Series([1, 1, np.nan, 2, 2, 2])
    assert np.isfinite(calculate_psi(reference, current))
    assert calculate_psi(pd.Series([1, 1]), pd.Series([1, 1])) == pytest.approx(0.0)


def test_later_split_sorts_by_date_and_uses_first_seventy_percent():
    frame = pd.DataFrame({
        "record_id": ["c", "a", "b", "e", "d", "f", "h", "g", "i", "j"],
        "date": ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-05",
                 "2026-01-04", "2026-01-06", "2026-01-08", "2026-01-07",
                 "2026-01-09", "2026-01-10"],
    })
    fitting, check = split_later_by_date(frame)
    assert len(fitting) == 7
    assert fitting["date"].max() < check["date"].min()
    assert set(fitting["record_id"]).isdisjoint(check["record_id"])


def test_promotion_requires_full_eight_percent_improvement():
    assert should_promote(10, 9.2)
    assert not should_promote(10, 9.21)
    assert not should_promote(0, 0)
    with pytest.raises(ValueError):
        should_promote(-1, 0)


def test_csv_hash_accepts_windows_newlines_without_weakening_content_check(tmp_path):
    source = b"first,second\n1,2\n"
    expected_hash = hashlib.sha256(source).hexdigest()
    path = tmp_path / "later.csv"
    path.write_bytes(source.replace(b"\n", b"\r\n"))
    assert _read_csv(tmp_path, "later.csv", expected_hash).to_dict("records") == [
        {"first": 1, "second": 2}
    ]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _read_csv(tmp_path, "later.csv", "0" * 64)
