-- Исходные таблицы из датасета MovieLens 20M: оценки и справочник фильмов.
-- Нужны один раз, чтобы поднять проект на новой базе с нуля.
--
-- Запуск: перейти в папку с датасетом (где лежат movie.csv и rating.csv)
-- и оттуда выполнить скрипт, указав полный путь к нему. psql спросит пароль.
--
--   cd C:\path\to\archive
--   psql -U postgres -d recsys -f C:\path\to\recsysmovie\sql\01_base_tables.sql
--
-- Почему так: \copy ищет файлы относительно папки, из которой запущен psql,
-- а подставить путь в \copy через переменную psql не умеет.
-- \copy (с обратной косой) читает файл на компьютере, где запущен psql, и отправляет
-- его в базу. COPY без косой читал бы файл сам сервер Postgres, а у службы
-- Postgres нет прав на папки пользователя.
-- Загрузка 20 млн оценок занимает несколько минут.

-- Если что-то пойдёт не так, остановиться на первой ошибке, а не выполнять дальше.
\set ON_ERROR_STOP on

-- Справочник фильмов: movie.csv (movieId, title, genres).
-- Жанры — одна строка через '|', например 'Adventure|Animation|Children'.
CREATE TABLE IF NOT EXISTS movies (
    movie_id INTEGER PRIMARY KEY,
    title    TEXT NOT NULL,
    genres   TEXT
);

-- Все оценки датасета. Первичный ключ (user_id, movie_id): один человек
-- оценивает один фильм один раз. Он же ускоряет поиск по user_id.
CREATE TABLE IF NOT EXISTS rating (
    user_id  INTEGER NOT NULL,
    movie_id INTEGER NOT NULL,
    rating   REAL,
    ts       TIMESTAMP,
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX IF NOT EXISTS rating_user_id_idx ON rating (user_id);

-- Загрузка данных. HEADER — первая строка файла содержит названия колонок, её пропустить.
-- Колонки в файле должны идти в том же порядке, что в скобках.
-- В rating.csv время записано как '2005-04-02 23:53:47', Postgres понимает его сам.
\copy movies (movie_id, title, genres) FROM 'movie.csv' WITH (FORMAT csv, HEADER true)
\copy rating (user_id, movie_id, rating, ts) FROM 'rating.csv' WITH (FORMAT csv, HEADER true)

-- Обновить статистику таблиц для планировщика запросов после большой загрузки.
ANALYZE movies;
ANALYZE rating;
