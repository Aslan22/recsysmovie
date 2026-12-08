"""
API целиком: от регистрации до рекомендаций моделью, как это делает интерфейс.

TestClient вызывает api.py напрямую, без запуска uvicorn. Движок базы в api.py
подменяется на движок с одним соединением, и в нём после запуска создаются
временные таблицы (см. conftest.py), поэтому настоящие данные не меняются.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine as real_create_engine, text

import config
from conftest import DB_AVAILABLE, create_temp_tables, needs_db

pytestmark = needs_db


def real_counts() -> tuple:
    """Число строк в настоящих таблицах, в которые пишет сервис."""
    engine = real_create_engine(config.RECSYS_DB_URL)
    with engine.connect() as conn:
        out = conn.execute(text(
            f'SELECT (SELECT count(*) FROM public.{config.TABLE_USERS_NEW}), '
            f'       (SELECT count(*) FROM public.{config.TABLE_RATING_NEW}), '
            f'       (SELECT sum(movie_cnt) FROM public.{config.TABLE_MOVIE_STATS})')).one()
    engine.dispose()
    return tuple(out)


@pytest.fixture(scope='module')
def counts_before():
    if not DB_AVAILABLE:
        pytest.skip('нет подключения к базе')
    return real_counts()


@pytest.fixture(scope='module')
def client(counts_before):
    import api
    original = api.create_engine
    api.create_engine = lambda url, **kw: real_create_engine(url, pool_size=1, max_overflow=0)
    try:
        with TestClient(api.app) as cl:        # здесь выполняется lifespan: модель, справочник
            create_temp_tables(api.state['engine'])
            yield cl
    finally:
        api.create_engine = original


def test_health(client):
    assert client.get('/health').json() == {'status': 'ok'}


def test_unknown_user(client):
    r = client.get('/users/999999999')
    assert r.status_code == 404


def test_full_scenario(client):
    # Регистрация: новый номер, холодный старт.
    r = client.post('/users')
    assert r.status_code == 201
    uid = r.json()['user_id']
    assert client.get(f'/users/{uid}').json() == {'user_id': uid, 'n_ratings': 0, 'cold_start': True}

    # Холодный старт: популярные фильмы без предсказаний модели.
    recs = client.get(f'/users/{uid}/recommendations').json()
    assert recs['mode'] == 'cold_start'
    assert len(recs['items']) == config.COLD_START_TOP_N
    assert all(it['predicted_rating'] is None for it in recs['items'])

    # 5 оценок — холодный старт заканчивается.
    rated = [it['movie_id'] for it in recs['items'][:config.COLD_START_MIN_RATINGS]]
    for mid, rating in zip(rated, [5.0, 4.5, 4.0, 3.5, 2.0]):
        r = client.post(f'/users/{uid}/ratings', json={'movie_id': mid, 'rating': rating})
        assert r.status_code == 201
    info = client.get(f'/users/{uid}').json()
    assert info['n_ratings'] == config.COLD_START_MIN_RATINGS and not info['cold_start']

    # Теперь подборку делает модель, и оценённых фильмов в ней нет.
    recs = client.get(f'/users/{uid}/recommendations').json()
    assert recs['mode'] == 'model'
    assert len(recs['items']) == config.TOP_K
    assert all(it['predicted_rating'] is not None for it in recs['items'])
    assert not {it['movie_id'] for it in recs['items']} & set(rated)

    # История: 5 оценок, новые сверху.
    history = client.get(f'/users/{uid}/ratings').json()
    assert [h['movie_id'] for h in history] == rated[::-1]


@pytest.mark.parametrize('body', [
    {'movie_id': 1, 'rating': 7},        # больше 5
    {'movie_id': 1, 'rating': 0},        # меньше 0.5
    {'movie_id': 1, 'rating': 3.7},      # не кратно 0.5
    {'movie_id': 1},                     # нет оценки
    {'movie_id': 'abc', 'rating': 4},    # не число
])
def test_bad_rating_is_422(client, body):
    uid = client.post('/users').json()['user_id']
    assert client.post(f'/users/{uid}/ratings', json=body).status_code == 422


def test_unknown_movie_is_404(client):
    uid = client.post('/users').json()['user_id']
    r = client.post(f'/users/{uid}/ratings', json={'movie_id': 999999999, 'rating': 4})
    assert r.status_code == 404


def test_real_tables_untouched(client, counts_before):
    """Регистрации и оценки выше ушли во временные таблицы, а не в настоящие."""
    assert real_counts() == counts_before
