"""Метрики ранжирования на примерах, посчитанных вручную. База не нужна."""
import math

import pytest

import metrics


# Рекомендовано 5 фильмов, понравились 3, из них в списке два: на 2-м и 5-м месте.
REC = [1, 2, 3, 4, 5]
REL = {2, 5, 9}


def test_precision():
    assert metrics.precision_at_k(REC, REL, 5) == pytest.approx(2 / 5)


def test_recall():
    # 2 из 3 понравившихся попали в топ-5.
    assert metrics.recall_at_k(REC, REL, 5) == pytest.approx(2 / 3)


def test_hit_rate():
    assert metrics.hit_rate_at_k(REC, REL, 5) == 1.0
    assert metrics.hit_rate_at_k([7, 8], REL, 5) == 0.0


def test_ndcg_by_hand():
    # DCG: попадания на позициях 2 и 5 -> 1/log2(3) + 1/log2(6).
    # IDCG: лучший случай — 3 понравившихся на позициях 1, 2, 3.
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics.ndcg_at_k(REC, REL, 5) == pytest.approx(dcg / idcg)


def test_ndcg_bounds():
    assert metrics.ndcg_at_k([9, 2, 5], REL, 3) == pytest.approx(1.0)   # идеальный порядок
    assert metrics.ndcg_at_k([7, 8], REL, 10) == 0.0                     # ни одного попадания


def test_ndcg_rewards_higher_position():
    # Одно и то же попадание выше в списке даёт больший NDCG.
    assert metrics.ndcg_at_k([2, 1, 3], REL, 3) > metrics.ndcg_at_k([1, 3, 2], REL, 3)


def test_only_first_k_count():
    # Попадание на 6-м месте не учитывается при K = 5.
    assert metrics.recall_at_k([1, 3, 4, 6, 7, 2], REL, 5) == 0.0


def test_empty_relevant_is_nan():
    assert math.isnan(metrics.recall_at_k(REC, set(), 5))
    assert math.isnan(metrics.ndcg_at_k(REC, set(), 5))


def test_mean_with_ci_skips_nan():
    mean, ci = metrics.mean_with_ci([0.0, 1.0, float('nan')])
    assert mean == pytest.approx(0.5)
    assert ci > 0
