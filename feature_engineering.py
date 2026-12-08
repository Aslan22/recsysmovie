import numpy as np
import pandas as pd

import config
import utils
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.types import Integer, Float, DateTime, REAL
from sqlalchemy.engine import Engine

def _exclusive_group_cumsum(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    excl = np.cumsum(values, axis=0) - values
    return excl - excl[starts]

import csv
from io import StringIO

def psql_insert_copy(table, conn, keys, data_iter):
    dbapi_conn = conn.connection
    with dbapi_conn.cursor() as cur:
        buf = StringIO()
        csv.writer(buf).writerows(data_iter)
        buf.seek(0)
        columns = ', '.join(f'"{k}"' for k in keys)
        name = f'{table.schema}.{table.name}' if table.schema else table.name
        cur.copy_expert(f'COPY {name} ({columns}) FROM STDIN WITH CSV', buf)

class FeatureEngineering():

    def __init__(self, table_name_in: str=config.TABLE_RATING_CUT,
                 user_indx: tuple=config.USER_ID_RANGE, engine: Engine=None):
        self.database_url = config.RECSYS_DB_URL
        self.user_indx = user_indx
        self.table_name_in = table_name_in
        if engine is None:
            self.engine = create_engine(self.database_url)
        else:
            self.engine = engine


    def get_movie_stats(self, movie_id: int=1) -> dict:
        q = pd.read_sql(
            text(f'SELECT * from {config.TABLE_MOVIE_STATS} WHERE movie_id=:mid'),
            con=self.engine,
            params={'mid': int(movie_id)}
        )
        if len(q) == 0:
            return {'movie_cnt':0,
                'av_rating_movie':np.nan}

        return {'movie_cnt':q.at[0, 'movie_cnt'],
                'av_rating_movie':q.at[0, 'movie_sum'] / q.at[0, 'movie_cnt']}


    def get_movies_stats(self, movie_ids) -> pd.DataFrame:
        """
        То же, что get_movie_stats, но сразу для многих фильмов и одним запросом.

        Возвращает таблицу с индексом movie_id (в том же порядке, что movie_ids)
        и колонками movie_cnt, av_rating_movie. Для фильмов, которых нет в movie_stats,
        как и в get_movie_stats: movie_cnt = 0, av_rating_movie = NaN.
        """
        ids = [int(m) for m in movie_ids]   # numpy-числа -> обычные int для psycopg2
        q = pd.read_sql(
            text(f'SELECT movie_id, movie_cnt, movie_sum FROM {config.TABLE_MOVIE_STATS} '
                 f'WHERE movie_id = ANY(:ids)'),
            con=self.engine,
            params={'ids': ids}
        ).set_index('movie_id')

        # reindex расставляет строки в порядке movie_ids (повторы сохраняются),
        # а для отсутствующих фильмов ставит NaN.
        q = q.reindex(ids)
        return pd.DataFrame({
            'movie_cnt': q['movie_cnt'].fillna(0),
            'av_rating_movie': q['movie_sum'] / q['movie_cnt'],
        }, index=q.index)


    def chunk_transform(self, engine, user_ids: tuple=config.USER_ID_RANGE, save_mode: bool=False, table_name: str=config.TABLE_RATING_UPD, load_option: str='sql', n_chunk: int=0):
        l, r = user_ids

        data = pd.read_sql(text(f'SELECT * '
                           'FROM ' + self.table_name_in +
                           ' WHERE'
                           ' user_id BETWEEN :le and :ri'), engine, params={'le':l, 'ri':r})
        data['ts'] = pd.to_datetime(data['ts'])

        x, y = data.drop(columns=['rating']), data['rating']
        x_transform = self.transform(x, y)
        feats = pd.read_sql(text('SELECT * '
                                 'FROM ' + config.TABLE_MOVIE_FEATS +
                                 ' WHERE'
                                 ' user_id BETWEEN :le and :ri'),
                            self.engine, params={'le': l, 'ri': r})

        feats['av_rating_movie'] = feats['movie_sum'] / np.where(feats['movie_cnt'] > 0, feats['movie_cnt'], np.nan)

        x_transform = x_transform.merge(feats[['user_id', 'movie_id',
                                      'movie_cnt', 'av_rating_movie']], on=['user_id', 'movie_id'], how='left')
        x_transform['rating'] = y

        del data

        if save_mode:
            if load_option == 'sql':
                inspect_ = inspect(engine)
                tables = inspect_.get_table_names(schema="public")

                if table_name not in tables:
                    if_exists = 'fail'
                else:
                    if_exists = 'append'


                x_transform.to_sql(
                    if_exists=if_exists,
                    index=False,
                    name=table_name,
                    con=engine,
                    method=psql_insert_copy
                )
            elif load_option == 'parquet':
                config.PARQUET_DIR.mkdir(parents=True, exist_ok=True)
                x_transform.to_parquet(config.PARQUET_DIR / f'{n_chunk}.parquet')




        return x_transform


    def forward(self, cut_size: int=config.CHUNK_SIZE, delete_bd: bool=True,
                table_name: str=config.TABLE_RATING_UPD, load_option: str='sql'):



        if delete_bd:
            if load_option == 'sql':
                with self.engine.begin() as conn:
                    conn.execute(text("DROP TABLE IF EXISTS "+table_name))
            else:
                config.N_PARQUET_FILES = 0

                fls = config.PARQUET_DIR.glob('*.parquet')
                for f in fls:
                    f.unlink()


        start, end = self.user_indx[0], self.user_indx[1]
        n_chunk = 0

        for i in range(start, end+1, cut_size):
            l, r = i, min(i + cut_size - 1, end)
            self.chunk_transform(engine=self.engine, user_ids=(l, r), save_mode=True,
                                 table_name=table_name, load_option=load_option, n_chunk=n_chunk)
            n_chunk += 1

        config.N_PARQUET_FILES = n_chunk





    def transform(self, x: pd.DataFrame, y: np.ndarray, last: bool=False) -> pd.DataFrame:

        user = x['user_id'].to_numpy()
        movie = x['movie_id'].to_numpy()
        ts = x['ts']
        rating = np.asarray(y, dtype=np.float64)


        order = np.lexsort((ts, user))

        user, movie, rating = user[order], movie[order], rating[order]

        n = len(user)
        is_start = np.ones(n, dtype=bool)
        is_start[1:] = user[1:] != user[:-1]
        starts = np.maximum.accumulate(np.where(is_start, np.arange(n), 0))

        cnt = np.arange(n) - starts
        cnt_nan = np.where(cnt > 0, cnt, np.nan)

        mean = _exclusive_group_cumsum(rating, starts) / cnt_nan
        mean_sq = _exclusive_group_cumsum(rating ** 2, starts) / cnt_nan
        std = np.sqrt(np.clip(mean_sq - mean ** 2, 0, None))

        r = pd.Series(rating)
        min_rate = r.groupby(user).cummin().groupby(user).shift().to_numpy()
        max_rate = r.groupby(user).cummax().groupby(user).shift().to_numpy()

        gm = utils.get_genre_matrix()
        g = gm.reindex(movie, fill_value=0).to_numpy(np.int32)
        g_cnt = _exclusive_group_cumsum(g, starts)

        ratios = (g_cnt / cnt_nan[:, None]).astype(np.float32)

        g_sum = _exclusive_group_cumsum(g*rating[:, None], starts)
        mean_rating = (g_sum/ np.where(g_cnt > 0, g_cnt, np.nan)).astype(np.float32)

        res = pd.DataFrame({
            'user_id': user,
            'count': cnt,
            'mean_rate': mean,
            'std_rate': std,
            'min_rate': min_rate,
            'max_rate': max_rate,
            'movie_id': movie
        })
        res[[f'ratio_{c}' for c in gm.columns]] = ratios
        res[[f'mean_{c}' for c in gm.columns]] = mean_rating

        res.index = order
        res = res.sort_index()
        res.index = x.index
        res['ts'] = ts
        res['year'] = ts.dt.year
        res['month'] = ts.dt.month
        res['day'] = ts.dt.day
        res['hour'] = ts.dt.hour

        res = res.join(gm, how='left', on='movie_id', rsuffix='_is_genre')
        if last:
            return res.iloc[-1, :]
        else:
            return res



    def make_rows(self, user_id: int=1, movie_ids: np.ndarray=None) -> list[dict]:
        """
        Признаки для пар (user_id, фильм-кандидат): по одной строке-словарю на каждый
        фильм из movie_ids, в том же порядке. Используется в Recommender.predict_rating.

        Как устроено. Признаки строки в transform() считаются только по оценкам ДО неё,
        поэтому кандидат добавляется в историю «виртуальной» строкой в самом конце,
        и её признаки — это признаки пользователя по всей истории. Из 64 признаков
        модели почти все (число оценок, средняя, std, min, max, доли и средние по
        жанрам) зависят только от пользователя и одинаковы для всех кандидатов.
        От кандидата зависят только его жанры, movie_cnt и av_rating_movie.

        Поэтому:
          1) признаки пользователя считаются ОДИН раз — transform() с одной
             виртуальной строкой (раньше transform вызывался по всей истории
             для каждого из 200 кандидатов);
          2) жанры всех кандидатов берутся из матрицы жанров одной индексацией;
          3) movie_cnt и av_rating_movie — одним запросом к movie_stats
             (раньше — отдельный запрос на каждого кандидата).
        Результат совпадает со старой версией (проверено тестом
        tests/test_features.py), а работает в десятки раз быстрее.
        """
        if movie_ids is None or len(movie_ids) == 0:
            return []
        movie_ids = [int(m) for m in movie_ids]

        X = pd.read_sql(
            text(f"SELECT * FROM {config.TABLE_RATING} WHERE user_id=:uid "
                 f"UNION ALL "
                 f"SELECT * FROM {config.TABLE_RATING_NEW} WHERE user_id=:uid"),
            con=self.engine, params={'uid':int(user_id)}
        )
        X['ts'] = pd.to_datetime(X['ts'])

        # Время виртуальной строки: на секунду позже самой поздней оценки.
        # Раньше здесь было pd.Timestamp.now(), и это ломалось в Docker: в контейнере
        # часы в UTC, а Postgres пишет время оценок по Москве (на 3 часа больше).
        # Свежие оценки из сервиса оказывались «в будущем» относительно виртуальной
        # строки и не попадали в признаки. Само время в признаки модели не входит,
        # важно только, чтобы строка стояла последней.
        last_ts = X['ts'].max() + pd.Timedelta(seconds=1) if len(X) else pd.Timestamp.now()

        # 1) Признаки пользователя: одна виртуальная строка, один transform.
        #    movie_id у неё — первый кандидат, но жанровые колонки ниже всё равно заменяются.
        X_ = pd.concat([X,
                        pd.DataFrame({'user_id': [user_id], 'movie_id': [movie_ids[0]],
                                      'rating': [0.0], 'ts': [last_ts]})
        ], ignore_index=True)
        user_row = self.transform(X_.drop(columns=['rating']), X_['rating'], last=True)

        # 2) Колонки, которые зависят от кандидата: жанры (как в transform, через матрицу
        #    жанров; для фильма, которого нет в матрице, — NaN, как при join в transform).
        gm = utils.get_genre_matrix()
        genres = gm.reindex(movie_ids)

        # 3) Статистики фильмов одним запросом.
        stats = self.get_movies_stats(movie_ids)

        # Склейка: строка пользователя, повторённая для каждого кандидата, + колонки кандидата.
        user_part = user_row.drop(labels=list(gm.columns) + ['movie_id'])
        rows = pd.DataFrame([user_part.to_dict()] * len(movie_ids))
        rows['movie_id'] = movie_ids
        rows[list(gm.columns)] = genres.to_numpy()
        rows['movie_cnt'] = stats['movie_cnt'].to_numpy()
        rows['av_rating_movie'] = stats['av_rating_movie'].to_numpy()
        return rows.to_dict('records')





