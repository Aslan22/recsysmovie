"""
Старая (медленная) версия FeatureEngineering.make_rows — эталон для теста.

Новая make_rows считает те же признаки, но быстрее. Тест tests/test_features.py
проверяет, что результаты совпадают. Здесь код сохранён как был, с одним
отличием: время виртуальной строки передаётся параметром (now), чтобы тест
не зависел от часового пояса машины.
"""
import pandas as pd
from sqlalchemy import text

import config


def make_rows_reference(fe, user_id: int, movie_ids, now=None) -> list[dict]:
    X = pd.read_sql(
        text(f"SELECT * FROM {config.TABLE_RATING} WHERE user_id=:uid "
             f"UNION ALL "
             f"SELECT * FROM {config.TABLE_RATING_NEW} WHERE user_id=:uid"),
        con=fe.engine, params={'uid': int(user_id)}
    )
    now = pd.Timestamp.now() if now is None else now
    data = []
    for i in movie_ids:
        q = fe.get_movie_stats(i)
        X_ = pd.concat([X,
                        pd.DataFrame({'user_id': [user_id], 'movie_id': [i], 'rating': [0.0],
                                      'ts': [now]})
                        ], ignore_index=True)
        data.append(fe.transform(X_.drop(columns=['rating']), X_['rating'], last=True).to_dict() | q)
    return data
