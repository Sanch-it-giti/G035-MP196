import pandas as pd

from src.fare_model.train import split_by_date


def test_date_split_keeps_same_day_together_and_future_out():
    frame = pd.DataFrame({"date": [f"2026-01-{day:02d}" for day in range(1, 11) for _ in range(2)]})
    train, valid = split_by_date(frame, 0.2)
    assert len(train) == 16 and len(valid) == 4
    assert train["date"].max() < valid["date"].min()
    assert set(train.index).isdisjoint(valid.index)
    assert len(train) + len(valid) == len(frame)
