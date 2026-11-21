"""
Интерфейс рекомендательного сервиса на Streamlit.

Интерфейс ничего не знает ни о базе, ни о модели: всё, что он умеет, — отправлять
HTTP-запросы в API (api.py) и показывать ответы. Поэтому сначала запускается API,
потом интерфейс, каждый в своём окне терминала:

    uvicorn api:app
    streamlit run app.py

Streamlit сам откроет страницу в браузере (обычно http://localhost:8501).

Главное, что нужно знать про Streamlit: при любом действии на странице
(нажатие кнопки, сдвиг ползунка) весь этот файл выполняется заново, сверху вниз.
Обычные переменные при этом теряются. Всё, что нужно помнить между такими
перезапусками (кто вошёл, какие фильмы сейчас на экране), хранится в
st.session_state — словаре, который Streamlit сохраняет для каждой вкладки браузера.
"""
import os

import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------------------------
# 1. Настройки
# ---------------------------------------------------------------------------

# Адрес API. Берётся из переменной окружения, потому что он зависит от того,
# где всё запущено: на своём компьютере это 127.0.0.1, а в Docker API будет
# жить в соседнем контейнере под другим именем.
API_URL = os.getenv('API_URL', 'http://127.0.0.1:8000')

# Варианты оценки для ползунка: 0.5, 1.0, ..., 5.0.
# config.py здесь намеренно не импортируется: при импорте он требует строку
# подключения к базе с паролем, а интерфейсу база не нужна. Если шкала
# разойдётся с API, ничего страшного не случится: неправильную оценку API
# всё равно отклонит, и интерфейс покажет его сообщение об ошибке.
RATING_OPTIONS = [x / 2 for x in range(1, 11)]
DEFAULT_RATING = 4.0

# Сколько секунд ждать ответа API. Рекомендации моделью считаются несколько секунд.
REQUEST_TIMEOUT = 60

MODE_NAMES = {
    'cold_start': 'популярные фильмы (у вас меньше 5 оценок)',
    'model': 'подбор моделью по вашим оценкам',
}


# ---------------------------------------------------------------------------
# 2. Обращение к API
# ---------------------------------------------------------------------------

def call_api(method: str, path: str, **kwargs):
    """
    Отправляет запрос в API и возвращает пару (данные, текст ошибки).
    При успехе ошибка None, при ошибке данные None.

    method — 'GET' или 'POST', path — адрес без хоста, например '/users/1'.
    kwargs уходят в requests как есть, например json={...} для тела запроса.
    """
    try:
        resp = requests.request(method, f'{API_URL}{path}', timeout=REQUEST_TIMEOUT, **kwargs)
    except requests.ConnectionError:
        # API не запущен или адрес неверный. Дальше страницу рисовать бессмысленно:
        # st.stop() прекращает выполнение файла на этом месте.
        st.error(f'Не удаётся подключиться к API по адресу {API_URL}. Запущен ли uvicorn?')
        st.stop()
    except requests.Timeout:
        return None, 'API не ответил вовремя, попробуйте ещё раз.'

    if resp.ok:   # код 2xx: 200, 201
        return resp.json(), None

    # Ошибки API приходят в поле detail. У 404 это строка
    # ('Пользователь 5 не найден'), у 422 — список ошибок проверки от pydantic.
    detail = resp.json().get('detail', resp.text)
    if isinstance(detail, list):
        detail = '; '.join(d.get('msg', str(d)) for d in detail)
    return None, f'Ошибка {resp.status_code}: {detail}'


# ---------------------------------------------------------------------------
# 3. Состояние между перезапусками
# ---------------------------------------------------------------------------

def init_state():
    # setdefault записывает значение, только если ключа ещё нет,
    # поэтому при каждом перезапуске файла состояние не сбрасывается.
    st.session_state.setdefault('user_id', None)     # кто вошёл
    st.session_state.setdefault('recs', None)        # последний ответ с рекомендациями
    st.session_state.setdefault('rated', {})         # movie_id -> оценка, поставленная в этом списке
    st.session_state.setdefault('flash', None)       # сообщение, которое нужно показать один раз


def login(user_id: int, flash: str | None = None):
    st.session_state.user_id = user_id
    st.session_state.recs = None
    st.session_state.rated = {}
    st.session_state.flash = flash


def logout():
    login(None)


# ---------------------------------------------------------------------------
# 4. Части страницы
# ---------------------------------------------------------------------------

def login_form():
    """
    Вход по номеру и регистрация. Показывается в основной части страницы, а не
    в боковой панели: на узком экране Streamlit сворачивает панель, и человек
    не увидел бы, куда вводить номер.
    """
    with st.container(border=True):
        st.subheader('Вход')
        user_id = st.number_input('Номер пользователя', min_value=1, step=1, value=None,
                                  placeholder='например, 1', key='login_id')
        if st.button('Войти', key='login_btn', disabled=user_id is None):
            # GET /users/{id} отвечает 404, если такого человека нет.
            _, err = call_api('GET', f'/users/{int(user_id)}')
            if err:
                st.error(err)
            else:
                login(int(user_id))
                st.rerun()   # перерисовать страницу сразу, уже с пользователем

    with st.container(border=True):
        st.subheader('Нет номера?')
        st.caption('Сервис выдаст новый номер. Первые рекомендации — популярные фильмы, '
                   'после 5 оценок подборку делает модель.')
        if st.button('Зарегистрироваться', key='register_btn'):
            data, err = call_api('POST', '/users')
            if err:
                st.error(err)
            else:
                login(data['user_id'],
                      flash=f'Ваш номер — {data["user_id"]}. Запомните его, чтобы войти в следующий раз.')
                st.rerun()


def user_header(user_id: int, user_info: dict):
    """Верх страницы для вошедшего: номер, число оценок, режим и кнопка выхода."""
    id_col, n_col, mode_col = st.columns([2, 1, 3])
    id_col.metric('Пользователь', user_id)
    n_col.metric('Оценок', user_info['n_ratings'])
    with mode_col:
        st.caption('Режим')
        st.write(MODE_NAMES['cold_start' if user_info['cold_start'] else 'model'])
        if st.button('Выйти', key='logout_btn'):
            logout()
            st.rerun()


def movie_card(item: dict, user_id: int):
    """Один фильм из рекомендаций: название, жанры, прогноз и выбор оценки."""
    mid = item['movie_id']
    with st.container(border=True):
        info_col, rate_col = st.columns([3, 2])

        with info_col:
            st.markdown(f'**{item["title"]}**')
            if item['genres']:
                st.caption(', '.join(item['genres']))
            if item['predicted_rating'] is not None:
                st.write(f'Прогноз модели: **{item["predicted_rating"]:.1f}**')

        with rate_col:
            if mid in st.session_state.rated:
                st.success(f'Ваша оценка: {st.session_state.rated[mid]}')
                return

            # У каждого виджета должен быть уникальный key, иначе Streamlit
            # не отличит ползунок одного фильма от ползунка другого.
            rating = st.select_slider('Оценка', options=RATING_OPTIONS, value=DEFAULT_RATING,
                                      key=f'slider_{mid}')
            if st.button('Оценить', key=f'rate_{mid}'):
                _, err = call_api('POST', f'/users/{user_id}/ratings',
                                  json={'movie_id': mid, 'rating': rating})
                if err:
                    st.error(err)
                else:
                    st.session_state.rated[mid] = rating
                    st.rerun()   # обновить число оценок вверху страницы


def recommendations_tab(user_id: int, user_info: dict):
    if st.button('Рекомендовать фильмы', type='primary', key='recommend_btn'):
        with st.spinner('Подбираем фильмы...'):
            data, err = call_api('GET', f'/users/{user_id}/recommendations')
        if err:
            st.error(err)
            return
        st.session_state.recs = data
        st.session_state.rated = {}

    recs = st.session_state.recs
    if recs is None:
        st.write('Нажмите кнопку, чтобы получить подборку.')
        return

    if recs['mode'] == 'cold_start':
        st.caption('Пока у вас мало оценок, показываем фильмы, которые высоко оценили все. '
                   'Оцените те, что смотрели.')
        # Список был получен на холодном старте, а оценок уже хватает:
        # подсказываем запросить новую подборку, теперь от модели.
        if not user_info['cold_start']:
            st.success('Оценок достаточно. Нажмите «Рекомендовать фильмы», '
                       'теперь подборку сделает модель.')
    else:
        st.caption('Подобрано моделью по вашим оценкам. '
                   'Прогноз — оценка, которую, по мнению модели, вы поставите фильму.')

    for item in recs['items']:
        movie_card(item, user_id)


def history_tab(user_id: int):
    data, err = call_api('GET', f'/users/{user_id}/ratings')
    if err:
        st.error(err)
        return
    if not data:
        st.write('Вы ещё ничего не оценили.')
        return

    df = pd.DataFrame(data)
    df['genres'] = df['genres'].str.join(', ')
    df['ts'] = pd.to_datetime(df['ts']).dt.strftime('%Y-%m-%d %H:%M')
    df = df[['title', 'genres', 'rating', 'ts']].rename(columns={
        'title': 'Фильм', 'genres': 'Жанры', 'rating': 'Оценка', 'ts': 'Когда'})
    st.caption('Последние оценки, новые сверху.')
    st.dataframe(df, hide_index=True, width='stretch')


# ---------------------------------------------------------------------------
# 5. Страница целиком
# ---------------------------------------------------------------------------
# Этот код выполняется при каждом перезапуске файла.

st.set_page_config(page_title='Рекомендации фильмов')
init_state()

st.title('Рекомендации фильмов')

user_id = st.session_state.user_id
if user_id is None:
    login_form()
    st.stop()   # дальше идёт страница для вошедшего, без пользователя её не рисуем

if st.session_state.flash:
    st.success(st.session_state.flash)
    st.session_state.flash = None   # показать один раз

# Свежие данные о пользователе: число оценок и режим. Запрашиваются при каждом
# перезапуске, поэтому после каждой оценки цифры вверху обновляются сами.
user_info, err = call_api('GET', f'/users/{user_id}')
if err:
    st.error(err)
    st.stop()

user_header(user_id, user_info)

rec_tab, hist_tab = st.tabs(['Рекомендации', 'Мои оценки'])
with rec_tab:
    recommendations_tab(user_id, user_info)
with hist_tab:
    history_tab(user_id)
