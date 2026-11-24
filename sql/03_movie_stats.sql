-- Статистики фильмов: сколько у фильма оценок и их сумма.
-- Используются в двух местах:
--   - FeatureEngineering.get_movie_stats(): признаки movie_cnt и av_rating_movie для модели;
--   - Recommender.top_films(): сглаженная средняя для холодного старта.
--
-- Хранится сумма, а не средняя: так статистику легко дополнять новой оценкой
-- (cnt + 1, sum + rating) без пересчёта по всем 20 млн строк.
--
-- Запуск из корня проекта (после 01_base_tables.sql):
--
--   psql -U postgres -d recsys -f sql/03_movie_stats.sql
--
-- Скрипт пересчитывает статистики по таблице rating заново, его можно запускать повторно.
-- Оценки из rating_new сюда пока не попадают: статистики посчитаны по датасету.

\set ON_ERROR_STOP on

CREATE TABLE IF NOT EXISTS movie_stats (
    movie_id  INTEGER PRIMARY KEY,
    movie_cnt BIGINT,   -- число оценок; COUNT(*) в Postgres возвращает BIGINT
    movie_sum REAL      -- сумма оценок
);

-- Пересчёт целиком внутри одной транзакции: если что-то упадёт посередине,
-- таблица останется в прежнем виде, а не наполовину пустой.
BEGIN;
TRUNCATE movie_stats;
INSERT INTO movie_stats (movie_id, movie_cnt, movie_sum)
SELECT movie_id, COUNT(*), SUM(rating)
FROM rating
GROUP BY movie_id;
COMMIT;

ANALYZE movie_stats;
