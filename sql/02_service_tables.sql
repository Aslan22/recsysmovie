-- Таблицы, в которые пишет веб-сервис (api.py -> recommender.py).
-- Датасет (таблица rating) сервис не меняет: всё новое лежит отдельно.
--
-- Запуск из корня проекта:
--
--   psql -U postgres -d recsys -f sql/02_service_tables.sql
--
-- IF NOT EXISTS: если таблица уже есть, команда ничего не делает,
-- поэтому скрипт можно запускать повторно без вреда для данных.

\set ON_ERROR_STOP on

-- Пользователи, зарегистрированные через сервис (POST /users).
-- Recommender.get_new_user_id() выдаёт номер больше всех, что есть в rating
-- и здесь, и сразу записывает его сюда. PRIMARY KEY не даст выдать
-- один номер двоим: второй INSERT с тем же номером упадёт.
CREATE TABLE IF NOT EXISTS users_new (
    user_id INTEGER PRIMARY KEY
);

-- Оценки, поставленные через сервис (POST /users/{id}/ratings).
-- Те же колонки, что в rating, поэтому обе таблицы можно склеить через UNION ALL.
-- Первичный ключ нужен для INSERT ... ON CONFLICT (user_id, movie_id) в
-- Recommender.add_rating(): повторная оценка того же фильма заменяет старую.
CREATE TABLE IF NOT EXISTS rating_new (
    user_id  INTEGER NOT NULL,
    movie_id INTEGER NOT NULL,
    rating   REAL,
    ts       TIMESTAMP,
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX IF NOT EXISTS rating_new_user_id_idx ON rating_new (user_id);
