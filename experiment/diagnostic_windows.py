"""Fixed earlier periods and nested training histories for Experiment 3."""
from math import ceil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from numbered_training import Features, VALIDATION_START, root
from max30_data import load_max30, inputs_max30


def windows(*, full_only=False, validation=None):
    """Use identical retained scoring IDs for each history length. Include start-time ties."""
    rows, train, _, observed, folds, _, config = load_max30(root)
    data = inputs_max30(root, rows, config)
    periods = [] if validation is True else [(str(i), *fold) for i, fold in enumerate(folds, 1)]
    if validation is not False:
        periods.append(("validation", train, observed, VALIDATION_START))
    for key, eligible, later, cutoff in periods:
        score = rows.loc[later.index]
        assert score.prediction_at.ge(cutoff).all()
        assert eligible.prediction_at.is_monotonic_increasing
        assert eligible.prediction_at.lt(cutoff).all() and eligible.resolved_at.lt(cutoff).all()
        assert not eligible.issue_key.isin(score.issue_key).any()
        for fraction in ((1.0,) if full_only or key == "validation" else (.5, .75, 1.0)):
            start = eligible.prediction_at.iloc[-ceil(fraction * len(eligible))]
            fit = rows.loc[eligible.index[eligible.prediction_at.ge(start)]]
            with threadpool_limits(limits=1):
                features = Features(data, fit, score, cutoff)
            yield key, fraction, fit, score, features
