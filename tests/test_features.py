"""
Быстрая make_rows должна давать ровно те же признаки, что старая медленная
(её код сохранён в tests/reference.py).
"""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

import config
import feature_engineering
from conftest import needs_db
from reference import make_rows_reference

# Время виртуальной строки для эталона: заведомо позже любых оценок.
FAR_FUTURE = pd.Timestamp('2100-01-01')

pytestmark = needs_db


@pytest.fixture(scope='module')
def fe(temp_engine):
    return feature_engineering.FeatureEngineering(engine=temp_engine)


@pytest.fixture(scope='module')
def candidates(temp_engine):
    with temp_engine.connect() as conn:
        ids = conn.execute(text(f'SELECT movie_id FROM {config.TABLE_MOVIES} '
                                f'ORDER BY movie_id LIMIT 40')).scalars().all()
        # фильм, которого нет в movie_stats (никто не оценивал)
        unrated = conn.execute(text(
            f'SELECT movie_id FROM {config.TABLE_MOVIES} m WHERE NOT EXISTS '
            f'(SELECT 1 FROM {config.TABLE_MOVIE_STATS} s WHERE s.movie_id = m.movie_id) LIMIT 1'
        )).scalar()
    return ids + [unrated, 999999999]   # 999999999 нет даже в справочнике


def as_frame(rows) -> np.ndarray:
    return pd.DataFrame(rows, columns=config.FEATS_CATBOOST).to_numpy(dtype=float)


def assert_same(old, new):
    a, b = as_frame(old), as_frame(new)
    assert a.shape == b.shape
    assert (np.isnan(a) == np.isnan(b)).all(), 'пропуски в разных местах'
    np.testing.assert_array_equal(np.nan_to_num(a), np.nan_to_num(b))


@pytest.mark.parametrize('user_id', [1, 2, 1000, 118205])
def test_same_as_reference(fe, candidates, user_id):
    """Пользователи датасета, включая одного с очень длинной историей (118205)."""
    old = make_rows_reference(fe, user_id, candidates, now=FAR_FUTURE)
    new = fe.make_rows(user_id, np.array(candidates))
    assert_same(old, new)


def test_order_and_movie_columns(fe, candidates):
    rows = fe.make_rows(1, candidates)
    assert [r['movie_id'] for r in rows] == candidates
    assert rows[-1]['movie_cnt'] == 0 and np.isnan(rows[-1]['av_rating_movie'])   # нет в movie_stats


def test_service_ratings_with_future_timestamps(temp_engine, fe, candidates):
    """
    Оценки из сервиса со временем «в будущем» (так бывает в Docker: Postgres пишет
    время по Москве, а часы контейнера в UTC) должны попадать в признаки.
    """
    user_id = 999999901
    with temp_engine.begin() as conn:
        for mid, r in [(1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 4.5)]:
            conn.execute(text(f'INSERT INTO {config.TABLE_RATING_NEW} VALUES '
                              f"(:u, :m, :r, now() + interval '3 hours')"),
                         {'u': user_id, 'm': mid, 'r': r})
    rows = fe.make_rows(user_id, candidates[:3])
    assert rows[0]['count'] == 5
    assert rows[0]['mean_rate'] == pytest.approx(np.mean([5.0, 4.0, 3.0, 2.0, 4.5]))
    assert_same(make_rows_reference(fe, user_id, candidates[:3], now=FAR_FUTURE), rows)


def test_empty_candidates(fe):
    assert fe.make_rows(1, []) == []
