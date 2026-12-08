"""
Офлайн-оценка качества рекомендаций: Recall@K, NDCG@K и др. (см. metrics.py).

Запуск из корня проекта (база должна быть запущена):

    python evaluate.py                          # все подходящие пользователи (~5 тыс.), 8 процессов
    python evaluate.py --n-users 500            # быстрее, но интервалы шире
    python evaluate.py --methods popular_mean two_tower two_tower+cb   # только часть методов

Результаты: reports/ranking_metrics.json (все числа) и reports/ranking_metrics.md (таблица).


Как устроена проверка
---------------------
Главное правило: модель не должна заранее знать то, что мы у неё спрашиваем.

1. Разбиение по времени. CatBoost обучалась на оценках до SPLIT_TS (это граница
   train/valid в orcestre.ipynb). Всё, что было до SPLIT_TS, — «прошлое»: по нему
   строятся признаки пользователя и статистики фильмов. Оценки после SPLIT_TS —
   «будущее»: то, что мы пытаемся угадать.

2. Другие пользователи. Модель обучалась на 10 000 случайных пользователей
   (выбранных с RANDOM_SEED). Для проверки берутся только те, кого среди них нет.

3. Понравившиеся фильмы (relevant) — оценки пользователя >= 4 после SPLIT_TS,
   только для фильмов, которые существовали до SPLIT_TS. Фильмы, вышедшие позже,
   не может порекомендовать ни один метод (о них ничего не известно), поэтому
   они не учитываются.

Как это сделано без изменений в recommender.py и feature_engineering.py
-----------------------------------------------------------------------
Эти модули читают таблицы rating, rating_new и movie_stats по имени. В каждом
процессе создаётся одно соединение с базой и в нём ВРЕМЕННЫЕ таблицы с теми же
именами (CREATE TEMP TABLE). Внутри этого соединения Postgres видит их вместо
настоящих, а при отключении удаляет. В них лежит только «прошлое»:
    rating      — оценки проверяемых пользователей до SPLIT_TS;
    rating_new  — пустая;
    movie_stats — число и сумма оценок фильмов до SPLIT_TS.
Так весь код сервиса работает как бы в момент SPLIT_TS. Настоящие таблицы не меняются.


Какие методы сравниваются
-------------------------
    popular_mean      — лучшие по сглаженной средней (Recommender.top_films, холодный старт)
    popular_count     — фильмы с наибольшим числом оценок
    random_all+cb     — 200 случайных фильмов из всех + CatBoost (первая версия сервиса)
    random_known+cb   — 200 случайных среди известных + CatBoost (режим 'random_known')
    top200_mean+cb    — 200 лучших по сглаженной средней + CatBoost (режим 'popular')
    two_tower         — топ-10 самой нейросети, без CatBoost
    two_tower+cb      — 200 кандидатов нейросети + CatBoost (режим 'two_tower')

Методы two_tower считаются, только если есть two_tower.py и обученная модель
(TwoTowerRetriever.load() работает). Нейросеть должна быть обучена только на оценках
до SPLIT_TS, иначе она заранее видит тестовый период, и сравнение нечестное.
Для пользователей без понравившихся фильмов до SPLIT_TS режим 'two_tower', как и в
сервисе, переключается на популярные кандидаты.

Для методов с отбором кандидатов отдельно считается recall кандидатов (cand_recall@200):
какая доля понравившихся фильмов вообще попала в 200 кандидатов. Это потолок:
выше него CatBoost подняться не может, он только переставляет кандидатов.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sqlalchemy import create_engine, text

import config
import metrics
import model
import recommender

# Граница train/valid при обучении CatBoost в orcestre.ipynb: последняя оценка
# train — 2008-11-24 20:51:20, первая оценка valid — 2008-11-24 20:51:29.
SPLIT_TS = '2008-11-24 20:51:21'

K = 10                    # длина оцениваемого списка рекомендаций
RELEVANT_RATING = 4.0     # оценка, начиная с которой фильм считается понравившимся
MIN_HISTORY = 20          # минимум оценок до SPLIT_TS, чтобы у пользователя были признаки

# Как в orcestre.ipynb: пользователи, на которых обучалась модель.
N_TRAIN_USERS = 10000

METHODS = ['popular_mean', 'popular_count', 'random_all+cb', 'random_known+cb', 'top200_mean+cb',
           'two_tower', 'two_tower+cb']
TWO_TOWER_METHODS = ['two_tower', 'two_tower+cb']


def two_tower_available() -> bool:
    """Есть ли two_tower.py и обученная модель."""
    try:
        import two_tower
        two_tower.TwoTowerRetriever.load()
        return True
    except (ImportError, FileNotFoundError) as e:
        print(f'Нейросеть недоступна ({e!r}), методы {TWO_TOWER_METHODS} пропущены.')
        return False


# ---------------------------------------------------------------------------
# 1. Выбор пользователей
# ---------------------------------------------------------------------------

def training_users() -> set[int]:
    """Пользователи, на которых обучалась CatBoost (тот же код, что в orcestre.ipynb)."""
    np.random.seed(config.RANDOM_SEED)
    return set(np.random.choice(a=range(1, 140000), size=N_TRAIN_USERS, replace=False).tolist())


def pick_users(n_users: int) -> tuple[list[int], int]:
    """
    Пользователи для проверки: не из обучения, с историей до SPLIT_TS и хотя бы
    одним понравившимся фильмом после. Из подходящих берётся n_users случайных.
    """
    engine = create_engine(config.RECSYS_DB_URL)
    q = text(f"""
        WITH pre AS (SELECT user_id, count(*) AS n_pre
                     FROM {config.TABLE_RATING} WHERE ts < :T GROUP BY user_id),
             post AS (SELECT user_id, count(*) FILTER (WHERE rating >= :rel) AS n_rel
                      FROM {config.TABLE_RATING} WHERE ts >= :T GROUP BY user_id)
        SELECT user_id FROM pre JOIN post USING (user_id)
        WHERE n_pre >= :min_hist AND n_rel >= 1
        ORDER BY user_id""")
    with engine.connect() as conn:
        users = conn.execute(q, {'T': SPLIT_TS, 'rel': RELEVANT_RATING,
                                 'min_hist': MIN_HISTORY}).scalars().all()
    engine.dispose()

    train = training_users()
    users = [u for u in users if u not in train]
    rng = np.random.default_rng(config.RANDOM_SEED)
    return sorted(rng.choice(users, size=min(n_users, len(users)), replace=False).tolist()), len(users)


# ---------------------------------------------------------------------------
# 2. «Машина времени»: временные таблицы в одном соединении
# ---------------------------------------------------------------------------

def make_past_engine(users: list[int]):
    """
    Соединение с базой, в котором rating, rating_new и movie_stats — это
    временные таблицы с данными только до SPLIT_TS (подробно — в начале файла).

    pool_size=1, max_overflow=0: у движка ровно одно соединение, и весь код
    (Recommender, FeatureEngineering, pd.read_sql) работает через него.
    Временные таблицы видны только в том соединении, где созданы.
    """
    engine = create_engine(config.RECSYS_DB_URL, pool_size=1, max_overflow=0)
    with engine.begin() as conn:
        conn.execute(text(f"""
            CREATE TEMP TABLE {config.TABLE_RATING} AS
            SELECT * FROM public.{config.TABLE_RATING}
            WHERE user_id = ANY(:users) AND ts < :T"""), {'users': users, 'T': SPLIT_TS})
        conn.execute(text(f'CREATE INDEX ON {config.TABLE_RATING} (user_id)'))
        conn.execute(text(f'CREATE TEMP TABLE {config.TABLE_RATING_NEW} '
                          f'(LIKE public.{config.TABLE_RATING_NEW} INCLUDING ALL)'))
        conn.execute(text(f"""
            CREATE TEMP TABLE {config.TABLE_MOVIE_STATS} AS
            SELECT movie_id, count(*) AS movie_cnt, sum(rating)::real AS movie_sum
            FROM public.{config.TABLE_RATING} WHERE ts < :T GROUP BY movie_id"""), {'T': SPLIT_TS})
        conn.execute(text(f'ALTER TABLE {config.TABLE_MOVIE_STATS} ADD PRIMARY KEY (movie_id)'))
        conn.execute(text(f'ANALYZE {config.TABLE_RATING}; ANALYZE {config.TABLE_MOVIE_STATS}'))
    return engine


def load_truth(users: list[int]) -> dict[int, set[int]]:
    """Понравившиеся фильмы каждого пользователя после SPLIT_TS (только известные до SPLIT_TS)."""
    engine = create_engine(config.RECSYS_DB_URL)
    # Два простых запроса вместо одного с подзапросом EXISTS: по movie_id в rating
    # нет индекса, и Postgres перебирал бы 20 млн строк для каждой оценки.
    df = pd.read_sql(text(f"""
        SELECT user_id, movie_id FROM public.{config.TABLE_RATING}
        WHERE user_id = ANY(:users) AND ts >= :T AND rating >= :rel"""),
        engine, params={'users': users, 'T': SPLIT_TS, 'rel': RELEVANT_RATING})
    with engine.connect() as conn:
        known = set(conn.execute(text(f'SELECT DISTINCT movie_id FROM public.{config.TABLE_RATING} '
                                      f'WHERE ts < :T'), {'T': SPLIT_TS}).scalars().all())
    engine.dispose()
    df = df[df['movie_id'].isin(known)]
    return {u: set(g['movie_id']) for u, g in df.groupby('user_id')}


# ---------------------------------------------------------------------------
# 3. Методы: каждый возвращает (рекомендации, кандидаты или None)
# ---------------------------------------------------------------------------

def seen_movies(engine, user_id: int) -> set[int]:
    with engine.connect() as conn:
        return set(conn.execute(text(f'SELECT movie_id FROM {config.TABLE_RATING} WHERE user_id = :u'),
                                {'u': user_id}).scalars().all())


def set_seed(engine, user_id: int) -> None:
    """Фиксирует random() в Postgres для этого пользователя: случайные кандидаты воспроизводимы."""
    with engine.connect() as conn:
        conn.execute(text('SELECT setseed(:s)'), {'s': (user_id % 10000) / 10000})


def rerank(rec: recommender.Recommender, user_id: int, cands, seen: set[int]) -> list[int]:
    """Убрать уже оценённые и отсортировать CatBoost — как в api.py."""
    cands = np.array([c for c in cands if c not in seen], dtype=np.int64)
    pred = rec.predict_rating(user_id=user_id, films=cands)
    return [int(x) for x in rec.rank(pred, top_k=K)]


def run_method(name: str, rec: recommender.Recommender, engine, user_id: int, seen: set[int]):
    if name == 'popular_mean':
        return [int(x) for x in rec.top_films(K, user_id=user_id)], None

    if name == 'popular_count':
        with engine.connect() as conn:
            ids = conn.execute(text(f"""
                SELECT movie_id FROM {config.TABLE_MOVIE_STATS}
                WHERE movie_id NOT IN (SELECT movie_id FROM {config.TABLE_RATING} WHERE user_id = :u)
                ORDER BY movie_cnt DESC LIMIT :k"""), {'u': user_id, 'k': K}).scalars().all()
        return [int(x) for x in ids], None

    if name == 'random_all+cb':
        # Как было в сервисе до отбора среди известных: случайные из всего справочника,
        # но только те, о которых до SPLIT_TS что-то известно (есть в movie_stats).
        set_seed(engine, user_id)
        with engine.connect() as conn:
            cands = conn.execute(text(f"""
                SELECT movie_id FROM {config.TABLE_MOVIE_STATS}
                ORDER BY random() LIMIT :n"""), {'n': config.N_CANDIDATES}).scalars().all()
        return rerank(rec, user_id, cands, seen), cands

    if name == 'random_known+cb':
        set_seed(engine, user_id)
        cands = [int(x) for x in rec.candidates(user_id=user_id, mode='random_known')]
        return rerank(rec, user_id, cands, seen), cands

    if name == 'top200_mean+cb':
        cands = [int(x) for x in rec.candidates(user_id=user_id, mode='popular')]
        return rerank(rec, user_id, cands, seen), cands

    if name in TWO_TOWER_METHODS:
        # Кандидаты нейросети, лучшие первыми, уже без оценённых. Это ровно то,
        # что сервис отдаёт CatBoost в режиме 'two_tower'.
        cands = [int(x) for x in rec.candidates(user_id=user_id, mode='two_tower')]
        if name == 'two_tower':
            return cands[:K], cands          # сама нейросеть: её первые K
        return rerank(rec, user_id, cands, seen), cands

    raise ValueError(name)


# ---------------------------------------------------------------------------
# 4. Один процесс обрабатывает свою часть пользователей
# ---------------------------------------------------------------------------

def worker(users: list[int], truth: dict[int, set[int]], methods: list[str]) -> list[dict]:
    engine = make_past_engine(users)
    cat_model = model.Model(model=CatBoostRegressor).load_model()
    rec = recommender.Recommender(engine=engine, model=cat_model)

    rows = []
    for user_id in users:
        relevant = truth.get(user_id, set())
        if not relevant:
            continue
        seen = seen_movies(engine, user_id)
        for name in methods:
            t0 = time.time()
            recs, cands = run_method(name, rec, engine, user_id, seen)
            row = {'user_id': user_id, 'method': name, 'n_relevant': len(relevant),
                   'seconds': time.time() - t0, **metrics.evaluate_user(recs, relevant, K)}
            if cands is not None:
                row[f'cand_recall@{config.N_CANDIDATES}'] = metrics.recall_at_k(
                    cands, relevant, config.N_CANDIDATES)
            rows.append(row)
    engine.dispose()
    return rows


# ---------------------------------------------------------------------------
# 5. Сводка и сохранение
# ---------------------------------------------------------------------------

def summarize(rows: list[dict], methods: list[str]) -> dict:
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if '@' in c]
    out = {}
    for name in methods:
        part = df[df['method'] == name]
        out[name] = {'n_users': int(part['user_id'].nunique()),
                     'seconds_per_user': round(float(part['seconds'].mean()), 3)}
        for col in metric_cols:
            if part[col].notna().any():
                mean, ci = metrics.mean_with_ci(part[col])
                out[name][col] = {'mean': round(mean, 4), 'ci95': round(ci, 4)}
    return out


def to_markdown(summary: dict, info: dict) -> str:
    cols = [f'recall@{K}', f'ndcg@{K}', f'precision@{K}', f'hit_rate@{K}', f'cand_recall@{config.N_CANDIDATES}']
    lines = [f'# Метрики ранжирования (K = {K})', '',
             f'Пользователей оценено: {info["n_evaluated"]} из {info["n_users"]} выбранных '
             f'({info["n_eligible"]} подходящих); у остальных все понравившиеся фильмы вышли '
             f'после границы. Граница по времени: {SPLIT_TS}, понравившийся фильм: оценка >= {RELEVANT_RATING}.',
             f'В среднем понравившихся фильмов в тесте на пользователя: {info["mean_relevant"]:.1f}.',
             'После ± — полуширина 95% доверительного интервала.', '',
             '| Метод | ' + ' | '.join(cols) + ' | сек/польз. |',
             '|---' * (len(cols) + 2) + '|']
    for name, m in summary.items():
        cells = [f'{m[c]["mean"]:.4f} ± {m[c]["ci95"]:.4f}' if c in m else '—' for c in cols]
        lines.append(f'| {name} | ' + ' | '.join(cells) + f' | {m["seconds_per_user"]:.2f} |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--n-users', type=int, default=0,
                        help='сколько пользователей взять; 0 — всех подходящих')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    parser.add_argument('--out', default='ranking_metrics',
                        help='имя файлов отчёта в reports/ (без расширения)')
    args = parser.parse_args()

    # Методы нейросети — только если она есть (иначе они молча совпали бы с 'popular').
    if any(m in TWO_TOWER_METHODS for m in args.methods) and not two_tower_available():
        args.methods = [m for m in args.methods if m not in TWO_TOWER_METHODS]

    t0 = time.time()
    users, n_eligible = pick_users(args.n_users if args.n_users > 0 else 10 ** 9)
    truth = load_truth(users)
    print(f'Пользователей: {len(users)} из {n_eligible} подходящих, '
          f'в среднем понравившихся: {np.mean([len(truth.get(u, ())) for u in users]):.1f}')

    # Пользователи делятся на части, каждая часть считается в отдельном процессе.
    chunks = [c.tolist() for c in np.array_split(users, args.workers) if len(c)]
    rows = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futures = [pool.submit(worker, c, {u: truth.get(u, set()) for u in c}, args.methods) for c in chunks]
        for f in futures:
            rows.extend(f.result())
            print(f'  готово строк: {len(rows)}, прошло {time.time() - t0:.0f} c')

    summary = summarize(rows, args.methods)
    info = {'n_users': len(users), 'n_eligible': n_eligible, 'split_ts': SPLIT_TS, 'k': K,
            'relevant_rating': RELEVANT_RATING, 'min_history': MIN_HISTORY,
            'n_candidates': config.N_CANDIDATES, 'candidate_min_ratings': config.CANDIDATE_MIN_RATINGS,
            # Только пользователи, у которых есть понравившиеся фильмы, — по ним и считались метрики.
            'n_evaluated': sum(1 for u in users if truth.get(u)),
            'mean_relevant': float(np.mean([len(truth[u]) for u in users if truth.get(u)])),
            'total_seconds': round(time.time() - t0)}

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / f'{args.out}.json', 'w', encoding='utf-8') as f:
        json.dump({'info': info, 'metrics': summary}, f, ensure_ascii=False, indent=2)
    md = to_markdown(summary, info)
    with open(config.REPORTS_DIR / f'{args.out}.md', 'w', encoding='utf-8') as f:
        f.write(md)
    print(md)
    print(f'Сохранено в {config.REPORTS_DIR}, всего {time.time() - t0:.0f} c')


if __name__ == '__main__':
    main()
