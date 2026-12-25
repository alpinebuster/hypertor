"""Validation scheduling must not depend on extra validation opportunities."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data/exps/supervised"))
from supervised_common import ValidationSchedule


def schedule(n=1419, **overrides):
    options = dict(train_count=n, batch_size=64, val_every=0, val_passes=10,
                   patience=8, warm_steps=100, growth_until=1000,
                   grow_source=True, push_every=200, max_steps=10000)
    options.update(overrides)
    return ValidationSchedule.build(**options)


@pytest.mark.parametrize("n,interval", [(272,43), (1419,222), (1721,269), (1964,307)])
def test_dataset_relative_cadence(n, interval):
    policy = schedule(n)
    assert policy.interval == interval
    assert 10 <= policy.nominal_passes(interval) < 10 + 64/n
    assert policy.patience_steps >= interval * 8
    assert policy.due(1) and policy.due(interval) and policy.due(200)
    assert policy.due(10000)


def test_no_stop_during_growth_or_immediately_after():
    policy = schedule(272)
    assert policy.phase_end == 1000
    assert policy.patience_steps == 400
    assert not policy.should_stop(1000, 1)
    assert not policy.should_stop(1399, 1)
    assert policy.should_stop(1400, 1)
    assert not policy.should_stop(1400, 1200)
    assert policy.should_stop(1600, 1200)


def test_explicit_step_cadence_and_no_early_stop():
    policy = schedule(val_every=250, patience=8)
    assert policy.interval == 250 and policy.patience_steps == 2000
    assert not policy.due(200)
    assert not policy.should_stop(4499, 2500)
    assert policy.should_stop(4500, 2500)
    assert not schedule(patience=0).should_stop(10000, 1)


def test_no_growth_or_push_small_training_pool():
    policy = schedule(3, push_every=0, grow_source=False)
    assert policy.interval == 10 and policy.phase_end == 100
    assert not policy.should_stop(179, 1)
    assert policy.should_stop(180, 1)


@pytest.mark.parametrize("kwargs", [{"val_passes":float("nan")}, {"val_every":-1}, {"patience":-1}])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        schedule(**kwargs)


@pytest.mark.parametrize("n,interval,horizon", [(272, 43, 3000), (1419, 222, 4440), (1964, 307, 6140)])
def test_relaxed_patience_and_minimum_step_floor(n, interval, horizon):
    policy = schedule(n, patience=20, min_patience_steps=3000)
    assert policy.interval == interval
    assert policy.patience_steps == horizon
    assert not policy.should_stop(1000 + horizon - 1, 1)
    assert policy.should_stop(1000 + horizon, 1)
    assert not policy.should_stop(2000 + horizon - 1, 2000)
    assert policy.should_stop(2000 + horizon, 2000)
    assert not schedule(n, patience=0, min_patience_steps=3000).should_stop(10000, 1)


def test_negative_minimum_patience_rejected():
    with pytest.raises(ValueError):
        schedule(min_patience_steps=-1)
