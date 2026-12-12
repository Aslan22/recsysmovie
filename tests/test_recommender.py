"""Recommender: режимы кандидатов, холодный старт, запись оценок и movie_stats."""
import numpy as np
import pytest
from sqlalchemy import text

import config
import recommender
from conftest import needs_db

pytestmark = needs_db

NEW_USER = 999999902   # такого номера нет ни в датасете, ни в сервисе


@pytest.fixture(scope='module')
def rec(temp_engine, cat_model):
    return recommender.Recommender(engine=temp_engine, model=cat_model, candidates_mode='popular')


def movie_stats(engine, movie_id):
    with engine.connect() as conn:
        return conn.execute(text(f'SELECT movie_cnt, movie_sum FROM {config.TABLE_MOVIE_STATS} '
                                 f'WHERE movie_id = :m'), {'m': movie_id}).one_or_none()


# --- кандидаты -------------------------------------------------------------

def test_popular_candidates_exclude_seen(rec):
    cands = rec.candidates(1, mode='popular')
    assert len(cands) == config.N_CANDIDATES
    assert not set(cands) & rec.seen_movies(1)


def test_random_known_candidates_are_known(rec, temp_engine):
    cands = [int(c) for c in rec.candidates(1, mode='random_known')]
    with temp_engine.connect() as conn:
        min_cnt = conn.execute(text(f'SELECT min(movie_cnt) FROM {config.TABLE_MOVIE_STATS} '
                                    f'WHERE movie_id = ANY(:ids)'), {'ids': cands}).scalar()
    assert len(cands) == config.N_CANDIDATES
    assert min_cnt >= config.CANDIDATE_MIN_RATINGS


def test_unknown_mode(temp_engine):
    with pytest.raises(ValueError):
        recommender.Recommender(engine=temp_engine, candidates_mode='bad')


class FakeRetriever:
    """Заглушка нейросети с тем же интерфейсом, что TwoTowerRetriever в two_tower.py."""
    def __init__(self):
        self.calls = []

    def recommend(self, history, n=200, exclude=()):
        self.calls.append((list(history), n, set(exclude)))
        return [m for m in range(1, 10 ** 6) if m not in exclude][:n]


def test_two_tower_uses_retriever(temp_engine):
    r = recommender.Recommender(engine=temp_engine, candidates_mode='popular')
    fake = FakeRetriever()
    r._retriever, r._retriever_loaded = fake, True   # подменяем загрузку модели
    cands = r.candidates(1, mode='two_tower')

    history, n, exclude = fake.calls[-1]
    assert n == config.N_CANDIDATES and len(cands) == n
    assert exclude == r.seen_movies(1)
    assert history == r.liked_history(1)
    assert 0 < len(history) <= config.TWO_TOWER_HISTORY


def test_liked_history_is_oldest_first(rec, temp_engine):
    history = rec.liked_history(1)
    with temp_engine.connect() as conn:
        ts = [conn.execute(text(f'SELECT ts FROM {config.TABLE_RATING} WHERE user_id = 1 AND movie_id = :m'),
                           {'m': m}).scalar() for m in history]
    assert ts == sorted(ts)


def test_two_tower_falls_back_to_popular(temp_engine):
    r = recommender.Recommender(engine=temp_engine, candidates_mode='popular')
    r._retriever, r._retriever_loaded = None, True   # модели нет
    assert list(r.candidates(1, mode='two_tower')) == list(r.candidates(1, mode='popular'))

    r._retriever = FakeRetriever()                    # модель есть, но истории нет
    assert list(r.candidates(NEW_USER, mode='two_tower')) == list(r.candidates(NEW_USER, mode='popular'))


class EmptyRetriever(FakeRetriever):
    """Нейросеть, у которой ни один лайк человека не попал в словарь: recommend возвращает []."""
    def recommend(self, history, n=200, exclude=()):
        self.calls.append((list(history), n, set(exclude)))
        return []


def test_two_tower_empty_answer_falls_back_to_popular(temp_engine):
    r = recommender.Recommender(engine=temp_engine, candidates_mode='popular')
    empty = EmptyRetriever()
    r._retriever, r._retriever_loaded = empty, True
    cands = r.candidates(1, mode='two_tower')
    assert empty.calls                                # нейросеть спросили...
    assert list(cands) == list(r.candidates(1, mode='popular'))   # ...и взяли популярные


# --- рекомендации ----------------------------------------------------------

def test_rec_excludes_seen(rec):
    out = list(rec.rec(1))
    assert len(out) == config.TOP_K
    assert not set(out) & rec.seen_movies(1)


def test_cold_start(rec):
    assert rec.is_cold_start(np.int64(NEW_USER))    # numpy-число тоже принимается
    assert len(rec.rec(NEW_USER)) == config.COLD_START_TOP_N
    assert not rec.is_cold_start(1)


# --- оценки и movie_stats --------------------------------------------------

def test_add_rating_updates_movie_stats(rec, temp_engine):
    user, movie = NEW_USER + 1, 318
    cnt0, sum0 = movie_stats(temp_engine, movie)

    rec.add_rating(user, movie, 4.5)                  # новая оценка: +1 и +4.5
    assert movie_stats(temp_engine, movie) == (cnt0 + 1, pytest.approx(sum0 + 4.5))

    rec.add_rating(user, movie, 2.0)                  # замена: число то же, сумма -2.5
    assert movie_stats(temp_engine, movie) == (cnt0 + 1, pytest.approx(sum0 + 2.0))
    assert rec.seen_movies(user) == {movie}


def test_add_rating_creates_movie_stats_row(rec, temp_engine):
    with temp_engine.connect() as conn:
        unrated = conn.execute(text(
            f'SELECT movie_id FROM {config.TABLE_MOVIES} m WHERE NOT EXISTS '
            f'(SELECT 1 FROM {config.TABLE_MOVIE_STATS} s WHERE s.movie_id = m.movie_id) LIMIT 1'
        )).scalar()
    rec.add_rating(NEW_USER + 2, unrated, 3.5)
    assert movie_stats(temp_engine, unrated) == (1, pytest.approx(3.5))


@pytest.mark.parametrize('bad', [0.0, -1, 5.5, 3.7])
def test_add_rating_rejects_bad_values(rec, bad):
    with pytest.raises(ValueError):
        rec.add_rating(NEW_USER + 3, 1, bad)
