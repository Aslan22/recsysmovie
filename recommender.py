import numpy as np
import pandas as pd

import config
import utils
from model import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import feature_engineering
from model import Model

class Recommender():
    def __init__(self, user_id: int=1, engine: Engine=None,
                 n_candidates: int=config.N_CANDIDATES,
                 candidates_mode: str=config.CANDIDATES_MODE, model: Model=None):

        if engine is None:
            self.engine = create_engine(config.RECSYS_DB_URL)
        else:
            self.engine = engine
        self.user_id = user_id
        self.n_candidates = n_candidates
        if candidates_mode not in config.CANDIDATES_MODES:
            raise ValueError(f'Неизвестный режим кандидатов {candidates_mode!r}, '
                             f'возможные: {config.CANDIDATES_MODES}')
        self.candidates_mode = candidates_mode
        self.model = model

        # Нейросеть для отбора кандидатов загружается один раз и хранится здесь.
        # _retriever_loaded — пробовали ли уже загрузить (чтобы при отсутствии
        # модели не пытаться снова на каждом запросе).
        self._retriever = None
        self._retriever_loaded = False
        if candidates_mode == 'two_tower':
            self.retriever()   # в сервисе — сразу при запуске, а не на первом запросе


    def retriever(self):
        """
        Нейросеть для отбора кандидатов (two_tower.TwoTowerRetriever) или None,
        если файла two_tower.py или обученной модели пока нет.

        Договорённость о том, что должно быть в two_tower.py:
            retriever = TwoTowerRetriever.load()            # из config.TWO_TOWER_DIR
            retriever.recommend(history, n=200, exclude=seen)
              history — movie_id понравившихся фильмов, по времени (старые первыми);
              exclude — movie_id, которые не возвращать (уже оценённые);
              возвращает список из n movie_id, лучшие первыми.
        """
        if not self._retriever_loaded:
            self._retriever_loaded = True
            try:
                import two_tower   # импорт здесь: без нейросети остальной сервис работает
                self._retriever = two_tower.TwoTowerRetriever.load()
            except (ImportError, FileNotFoundError) as e:
                print(f'Нейросеть для кандидатов не загружена ({e!r}), '
                      f'вместо неё будут популярные кандидаты.')
                self._retriever = None
        return self._retriever


    def seen_movies(self, user_id: int) -> set[int]:
        """Все фильмы, которые человек уже оценил: из датасета и из сервиса."""
        with self.engine.connect() as connect:
            ids = connect.execute(
                text(f'SELECT movie_id FROM {config.TABLE_RATING} WHERE user_id = :uid '
                     f'UNION '
                     f'SELECT movie_id FROM {config.TABLE_RATING_NEW} WHERE user_id = :uid'),
                parameters={'uid': int(user_id)}
            ).scalars().all()
        return set(ids)


    def liked_history(self, user_id: int, limit: int=config.TWO_TOWER_HISTORY) -> list[int]:
        """
        Последние limit понравившихся фильмов (оценка >= LIKED_RATING) из обеих таблиц,
        по времени: старые первыми. Это история, по которой нейросеть строит
        вектор пользователя.
        """
        with self.engine.connect() as connect:
            ids = connect.execute(
                text(f'SELECT movie_id FROM ('
                     f'  SELECT movie_id, ts FROM {config.TABLE_RATING} '
                     f'  WHERE user_id = :uid AND rating >= :liked '
                     f'  UNION ALL '
                     f'  SELECT movie_id, ts FROM {config.TABLE_RATING_NEW} '
                     f'  WHERE user_id = :uid AND rating >= :liked'
                     f') h ORDER BY ts DESC LIMIT :n'),
                parameters={'uid': int(user_id), 'liked': config.LIKED_RATING, 'n': int(limit)}
            ).scalars().all()
        return list(reversed(ids))   # в запросе новые первыми (чтобы LIMIT брал последние)


    def candidates(self, user_id: int=None, mode: str=None) -> np.ndarray:
        """
        Отбор n_candidates фильмов, которые потом ранжирует CatBoost.
        mode — режим (см. config.CANDIDATES_MODE); по умолчанию — режим этого Recommender.
        Отдельный параметр нужен evaluate.py, чтобы сравнивать режимы на одном объекте.
        """
        if user_id is None:
            user_id = self.user_id
        if mode is None:
            mode = self.candidates_mode

        if mode == 'random_known':
            # Случайные фильмы, но только среди известных: у которых в датасете не меньше
            # CANDIDATE_MIN_RATINGS оценок. Если брать из всех ~27 тыс. фильмов, почти все
            # кандидаты оказываются малоизвестными, и модели не из чего выбрать то,
            # что человек мог бы узнать. Число оценок берётся из movie_stats.
            candidates_ = pd.read_sql(
                text(f'SELECT movie_id FROM {config.TABLE_MOVIE_STATS} '
                     f'WHERE movie_cnt >= :min_cnt '
                     f'ORDER BY random() '
                     f'LIMIT :n'),
                self.engine,
                params={'min_cnt': config.CANDIDATE_MIN_RATINGS, 'n': int(self.n_candidates)})
            return candidates_['movie_id'].to_numpy()

        if mode == 'two_tower':
            retriever = self.retriever()
            history = self.liked_history(user_id) if retriever is not None else []
            # Без модели или без понравившихся фильмов нейросети не из чего строить
            # вектор пользователя — тогда работает запасной вариант, популярные.
            # Пустой ответ нейросети — то же самое: все лайки человека вне её словаря
            # (редкие или новые фильмы), и recommend вернул [].
            if retriever is not None and history:
                ids = retriever.recommend(history, n=self.n_candidates,
                                          exclude=self.seen_movies(user_id))
                if len(ids) > 0:
                    return np.array(ids, dtype=np.int64)
            mode = 'popular'

        if mode == 'popular':
            # Лучшие по сглаженной средней, уже без оценённых этим человеком.
            return self.top_films(self.n_candidates, user_id=user_id).to_numpy()

        raise ValueError(f'Неизвестный режим кандидатов {mode!r}')


    def predict_rating(self, user_id: int=None, films: np.ndarray=None):

        if user_id is None:
            user_id = self.user_id
        if films is None or len(films) == 0:
            return pd.DataFrame({'movie_id': [], 'rating': []})
        x = pd.DataFrame(
            feature_engineering.FeatureEngineering(engine=self.engine).make_rows(user_id=user_id, movie_ids=films),
        columns=config.FEATS_CATBOOST)
        y = self.model.predict(x)
        return pd.DataFrame({
            'movie_id':films,
            'rating':y
        })

    def rank(self, data: pd.DataFrame, top_k: int = config.TOP_K):
        return data.nlargest(top_k, 'rating')['movie_id']


    def is_cold_start(self, user_id: int=1):
        # connect(), а не begin(): здесь только чтение, транзакция на запись не нужна.
        # int(): numpy-число (например, из массива) psycopg2 передать в запрос не умеет.
        with self.engine.connect() as connect:
            d = connect.execute(
                text(f'SELECT '
                     f'(SELECT count(*) FROM {config.TABLE_RATING} '
                     f'WHERE user_id=:uid) + '
                     f'(SELECT count(*) FROM {config.TABLE_RATING_NEW} '
                     f'WHERE user_id=:uid)'), parameters={'uid': int(user_id)}
            ).scalar()

        return d < config.COLD_START_MIN_RATINGS


    def top_films(self, n: int=10, user_id: int=None):

        seen = ''
        params = {'m': config.COLD_START_SMOOTHING, 'n': int(n)}
        if user_id is not None:
            seen = (f'WHERE s.movie_id NOT IN ('
                    f'SELECT movie_id FROM {config.TABLE_RATING} WHERE user_id = :uid '
                    f'UNION ALL '
                    f'SELECT movie_id FROM {config.TABLE_RATING_NEW} WHERE user_id = :uid) ')
            params['uid'] = int(user_id)


        top = pd.read_sql(
            text(f'WITH g AS (SELECT SUM(movie_sum) / SUM(movie_cnt) AS c '
                 f'           FROM {config.TABLE_MOVIE_STATS}) '
                 f'SELECT s.movie_id '
                 f'FROM {config.TABLE_MOVIE_STATS} s CROSS JOIN g '
                 f'{seen}'
                 f'ORDER BY (s.movie_sum + :m * g.c) / (s.movie_cnt + :m) DESC '
                 f'LIMIT :n'),
            con=self.engine, params=params
        )
        return top['movie_id']


    def rec(self, user_id: int=None):
        if user_id is None:
            user_id = self.user_id
        if self.is_cold_start(user_id):
            return self.top_films(n=config.COLD_START_TOP_N, user_id=user_id)

        cands = self.candidates(user_id=user_id)
        # Уже оценённые фильмы рекомендовать незачем (так же делает api.py).
        seen = self.seen_movies(user_id)
        cands = np.array([c for c in cands if int(c) not in seen], dtype=np.int64)
        mo_ra = self.predict_rating(user_id=user_id, films=cands)
        return self.rank(mo_ra, top_k=config.TOP_K)

    def add_rating(self, user_id: int=1, movie_id: int=1, rating: float=0.0):
        """
        Записывает оценку в rating_new и обновляет статистики фильма в movie_stats.
        Повторная оценка того же фильма заменяет старую.
        """
        rating = float(rating)
        # Оценка должна быть на шкале MovieLens: от RATING_MIN до RATING_MAX с шагом RATING_STEP.
        # Сравнение с допуском, потому что дробные числа хранятся неточно.
        steps = (rating - config.RATING_MIN) / config.RATING_STEP
        if not (config.RATING_MIN <= rating <= config.RATING_MAX) or abs(steps - round(steps)) > 1e-9:
            raise ValueError(f'Оценка должна быть от {config.RATING_MIN} до {config.RATING_MAX} '
                             f'с шагом {config.RATING_STEP}, получено {rating}')

        params = {'uid': int(user_id), 'mid': int(movie_id), 'r': rating}
        # Всё в одной транзакции: либо записались и оценка, и статистика, либо ничего.
        with self.engine.begin() as connect:
            # Прежняя оценка этого фильма (если человек её меняет). Нужна, чтобы
            # поправить сумму в movie_stats. FOR UPDATE блокирует строку до конца
            # транзакции, чтобы её не поменял параллельный запрос.
            old = connect.execute(
                text(f'SELECT rating FROM {config.TABLE_RATING_NEW} '
                     f'WHERE user_id = :uid AND movie_id = :mid FOR UPDATE'),
                parameters=params
            ).scalar()

            connect.execute(
                text(f'INSERT INTO {config.TABLE_RATING_NEW} (user_id, movie_id, rating, ts) '
                     f'VALUES (:uid, :mid, :r, now()) '
                     f'ON CONFLICT (user_id, movie_id) DO UPDATE SET rating = EXCLUDED.rating, ts = now()'),
                parameters=params
            )

            # Статистики фильма: число оценок и их сумма. От них зависят признаки модели
            # (movie_cnt, av_rating_movie) и список популярных на холодном старте.
            if old is None:
                # Новая оценка: +1 к числу и +rating к сумме. Если фильма ещё нет
                # в movie_stats (его никто не оценивал), строка создаётся.
                connect.execute(
                    text(f'INSERT INTO {config.TABLE_MOVIE_STATS} (movie_id, movie_cnt, movie_sum) '
                         f'VALUES (:mid, 1, :r) '
                         f'ON CONFLICT (movie_id) DO UPDATE SET '
                         f'movie_cnt = {config.TABLE_MOVIE_STATS}.movie_cnt + 1, '
                         f'movie_sum = {config.TABLE_MOVIE_STATS}.movie_sum + EXCLUDED.movie_sum'),
                    parameters=params
                )
            else:
                # Замена оценки: число оценок то же, сумма меняется на разницу.
                connect.execute(
                    text(f'UPDATE {config.TABLE_MOVIE_STATS} '
                         f'SET movie_sum = movie_sum + :delta WHERE movie_id = :mid'),
                    parameters={'mid': int(movie_id), 'delta': rating - float(old)}
                )

    def get_new_user_id(self):
        with self.engine.connect() as connect:
            m = connect.execute(
                text(f'SELECT GREATEST('
                     f'(SELECT max(user_id) FROM {config.TABLE_USERS_NEW}), '
                     f'(SELECT max(user_id) FROM {config.TABLE_RATING}))')
            ).scalar()

        with self.engine.begin() as connect:
            connect.execute(text(f'INSERT INTO {config.TABLE_USERS_NEW}(user_id) '
                            f'VALUES(:m)'), parameters={'m':m+1})

        return m + 1


