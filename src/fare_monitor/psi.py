"""Population Stability Index for numeric features."""

import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    """Compare two numeric populations using reference-population quantiles.

    Missing values are treated as their own population bin. Duplicate
    quantile boundaries are collapsed, which keeps constant/tied features
    well-defined while retaining at most ``bins`` value intervals.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")
    reference = pd.to_numeric(pd.Series(reference), errors="raise").to_numpy(dtype=float)
    current = pd.to_numeric(pd.Series(current), errors="raise").to_numpy(dtype=float)
    if not len(reference) or not len(current):
        raise ValueError("PSI requires non-empty reference and current populations")
    if np.isinf(reference).any() or np.isinf(current).any():
        raise ValueError("PSI inputs must not contain infinite values")

    reference_values = reference[~np.isnan(reference)]
    if not len(reference_values):
        raise ValueError("PSI reference population has no non-missing values")
    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    inner_edges = np.unique(np.quantile(reference_values, quantiles))
    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    category_count = len(edges)  # value intervals plus the missing-value bin

    def counts(values):
        non_missing = values[~np.isnan(values)]
        value_bins = pd.cut(non_missing, bins=edges, labels=False, include_lowest=True)
        result = np.bincount(value_bins.astype(int), minlength=category_count - 1)
        return np.append(result, len(values) - len(non_missing)).astype(float)

    expected = counts(reference)
    actual = counts(current)
    smoothing = 1e-6
    expected_share = (expected + smoothing) / (len(reference) + smoothing * category_count)
    actual_share = (actual + smoothing) / (len(current) + smoothing * category_count)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))