"""
Метрики качества рекомендаций (ранжирования).

MSE, по которой подбиралась CatBoost, отвечает на вопрос «насколько точно модель
угадывает оценку». Для рекомендаций важно другое: попали ли в короткий список
(топ-K) фильмы, которые человек потом действительно оценил высоко, и как высоко
они там стоят. Это измеряют метрики ниже.

Все функции принимают:
    recommended — список movie_id в порядке рекомендации (первый — самый лучший);
    relevant    — множество movie_id, которые человеку на самом деле понравились
                  (в evaluate.py это его оценки >= 4 в тестовом периоде);
    k           — длина списка, которую оцениваем.

Релевантность бинарная: фильм либо понравился (1), либо нет (0).
"""
import numpy as np


def hits_at_k(recommended, relevant, k: int) -> np.ndarray:
    """Массив длины min(k, len(recommended)): 1 — фильм на этой позиции понравился, 0 — нет."""
    top = list(recommended)[:k]
    return np.array([1.0 if mid in relevant else 0.0 for mid in top])


def precision_at_k(recommended, relevant, k: int) -> float:
    """Какая доля из k рекомендованных фильмов понравилась."""
    return float(hits_at_k(recommended, relevant, k).sum() / k)


def recall_at_k(recommended, relevant, k: int) -> float:
    """
    Какая доля всех понравившихся фильмов попала в топ-k.
    Если человеку понравилось 30 фильмов, а в топ-10 попало 3, recall = 0.1.
    """
    if not relevant:
        return float('nan')
    return float(hits_at_k(recommended, relevant, k).sum() / len(relevant))


def hit_rate_at_k(recommended, relevant, k: int) -> float:
    """1, если в топ-k есть хотя бы один понравившийся фильм, иначе 0."""
    return float(hits_at_k(recommended, relevant, k).sum() > 0)


def ndcg_at_k(recommended, relevant, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain.

    В отличие от recall, учитывает позицию: попадание на 1-е место ценнее,
    чем на 10-е. Каждое попадание на позиции i (считая с 1) приносит 1 / log2(i + 1):
    1-е место — 1.0, 2-е — 0.63, 3-е — 0.5, 10-е — 0.29. Сумма называется DCG.

    DCG делится на IDCG — лучшее возможное значение, когда все понравившиеся
    фильмы стоят в самом начале списка. Поэтому NDCG от 0 до 1, и 1 означает
    идеальный порядок.
    """
    if not relevant:
        return float('nan')
    hits = hits_at_k(recommended, relevant, k)
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))       # позиции 1..k -> log2(2..k+1)
    dcg = float((hits * discounts).sum())
    n_ideal = min(len(relevant), k)
    idcg = float((1.0 / np.log2(np.arange(2, n_ideal + 2))).sum())
    return dcg / idcg


# Метрики, которые считает evaluate.py. Ключ — название в отчёте.
METRICS = {
    'recall': recall_at_k,
    'ndcg': ndcg_at_k,
    'precision': precision_at_k,
    'hit_rate': hit_rate_at_k,
}


def evaluate_user(recommended, relevant, k: int) -> dict:
    """Все метрики для одного пользователя, например {'recall@10': 0.1, 'ndcg@10': 0.2, ...}."""
    return {f'{name}@{k}': fn(recommended, relevant, k) for name, fn in METRICS.items()}


def mean_with_ci(values) -> tuple[float, float]:
    """
    Среднее по пользователям и полуширина 95% доверительного интервала (1.96 * std / sqrt(n)).
    Интервал показывает, насколько разница между методами может быть случайной:
    если интервалы двух методов сильно пересекаются, разницу нельзя считать надёжной.
    """
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return float('nan'), float('nan')
    ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan')
    return float(v.mean()), float(ci)
