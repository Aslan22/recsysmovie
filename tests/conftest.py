"""
Общие заготовки (фикстуры) для тестов. pytest находит этот файл сам.

Главная идея — тесты не должны портить настоящую базу. Поэтому:
  - у движка ровно одно соединение (pool_size=1, max_overflow=0);
  - в этом соединении создаются ВРЕМЕННЫЕ таблицы users_new, rating_new и movie_stats
    с теми же именами. Внутри соединения Postgres видит их вместо настоящих,
    а при отключении удаляет. Код сервиса работает как обычно, но пишет во временные.
Таблицы rating и movies только читаются, их копировать не нужно.
"""
import pytest
from sqlalchemy import create_engine, text


def db_available() -> bool:
    """Доступна ли база. Если нет — тесты с базой пропускаются, а не падают."""
    try:
        import config
        engine = create_engine(config.RECSYS_DB_URL)
        with engine.connect() as conn:
            conn.execute(text('SELECT 1'))
        engine.dispose()
        return True
    except Exception:
        return False


DB_AVAILABLE = db_available()
needs_db = pytest.mark.skipif(not DB_AVAILABLE, reason='нет подключения к базе')


def create_temp_tables(engine) -> None:
    """Временные копии таблиц, в которые пишет сервис. movie_stats копируется с данными."""
    import config
    with engine.begin() as conn:
        conn.execute(text(f'CREATE TEMP TABLE {config.TABLE_USERS_NEW} '
                          f'(LIKE public.{config.TABLE_USERS_NEW} INCLUDING ALL)'))
        conn.execute(text(f'CREATE TEMP TABLE {config.TABLE_RATING_NEW} '
                          f'(LIKE public.{config.TABLE_RATING_NEW} INCLUDING ALL)'))
        conn.execute(text(f'CREATE TEMP TABLE {config.TABLE_MOVIE_STATS} '
                          f'(LIKE public.{config.TABLE_MOVIE_STATS} INCLUDING ALL)'))
        conn.execute(text(f'INSERT INTO {config.TABLE_MOVIE_STATS} '
                          f'SELECT * FROM public.{config.TABLE_MOVIE_STATS}'))


def single_connection_engine():
    import config
    return create_engine(config.RECSYS_DB_URL, pool_size=1, max_overflow=0)


@pytest.fixture(scope='module')
def temp_engine():
    """Движок с одним соединением и временными таблицами; общий на файл с тестами."""
    if not DB_AVAILABLE:
        pytest.skip('нет подключения к базе')
    engine = single_connection_engine()
    create_temp_tables(engine)
    yield engine
    engine.dispose()   # соединение закрывается, временные таблицы исчезают


@pytest.fixture(scope='module')
def cat_model():
    """Обученная CatBoost (artifacts/models/catboost/catboost.cbm)."""
    if not DB_AVAILABLE:
        pytest.skip('нет подключения к базе')
    from catboost import CatBoostRegressor
    import model
    try:
        return model.Model(model=CatBoostRegressor).load_model()
    except FileNotFoundError as e:
        pytest.skip(f'нет обученной модели: {e}')
