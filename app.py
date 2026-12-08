"""Run: streamlit run app.py"""
import json
import logging
import os
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).parent.resolve()
DATA_DIR = Path(os.getenv('STUDYAI_DATA_DIR', ROOT / 'data')).resolve()
os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from studyai.engine import Engine

st.set_page_config(page_title='StudyAI · Помощник студента', page_icon='📘', layout='wide')
st.markdown('''<style>
.block-container {max-width:1180px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3 {color:#17304B;letter-spacing:-.03em}
[data-testid="stSidebar"] {background:#F2F7FC;border-right:1px solid #E1EAF3}
[data-testid="stChatMessage"] {border:1px solid #E5EDF3;border-radius:16px;background:#FAFCFE}
.hero-label {font-size:12px;letter-spacing:.16em;color:#078C95;font-weight:700;margin-bottom:12px}
.hero-title {font-size:46px;font-weight:750;line-height:1.13;color:#17304B;letter-spacing:-.045em;margin-bottom:14px}
.hero-desc {font-size:17px;color:#60758B;max-width:760px;line-height:1.6;margin-bottom:26px}
[data-testid="stMetric"] {padding:8px 0}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    return Engine(DATA_DIR, os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434'))


engine = get_engine()


def fail(exc):
    logging.exception('StudyAI operation failed')
    if isinstance(exc, ValueError):
        st.error(str(exc))
    else:
        st.error('Операция не завершена. Проверьте подключение к Ollama и наличие моделей. Подробности ниже.')
        with st.expander('Подробности ошибки'):
            st.code(str(exc)[:1500], language=None)


def show_sources(sources, key_prefix='search'):
    if not sources:
        return
    st.caption('Найденные фрагменты для проверки. Их наличие само по себе не гарантирует правильность ответа.')
    for i, source in enumerate(sources, 1):
        with st.expander(f'[{i}] {source["name"]} · {source["location"]}'):
            st.text(source['text'])
            st.caption(f'Фрагмент {source["chunk"]} · Косинусное сходство {source["similarity"]:.3f}')
            doc = engine.db.document(source['doc_id'])
            if doc and Path(doc['path']).is_file():
                st.download_button('Скачать исходный документ', Path(doc['path']).read_bytes(),
                                   file_name=doc['name'], key=f'{key_prefix}-source-{source["doc_id"]}-{i}-{source["chunk"]}')
            elif doc is None:
                st.caption('Документ удалён. Здесь сохранён фрагмент из истории.')


with st.sidebar:
    st.markdown('## 📘 StudyAI')
    st.caption('Ваши материалы. Понятные объяснения.')
    st.divider()
    courses = engine.db.courses()
    names = {c['id']: c['name'] for c in courses}
    course = st.selectbox('Учебный курс', list(names), format_func=names.get, key='selected_course')
    with st.expander('Добавить курс'):
        with st.form('create-course', clear_on_submit=True):
            new_course = st.text_input('Название курса', max_chars=80, placeholder='Например, программирование')
            if st.form_submit_button('Создать курс', use_container_width=True):
                try:
                    engine.db.create_course(new_course)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    page = st.radio('Раздел', ['Помощник', 'Материалы', 'Эксперимент', 'Как это работает'], label_visibility='collapsed')
    st.divider()
    models, model_error = engine.models()
    if model_error:
        st.warning('Ollama не запущена')
        model = 'qwen2.5:3b'
    elif not models:
        st.warning('В Ollama пока нет моделей')
        model = 'qwen2.5:3b'
    else:
        default = models.index('qwen2.5:3b') if 'qwen2.5:3b' in models else 0
        model = st.selectbox('Языковая модель', models, index=default)
        st.caption('● Ollama подключена')
        if model == 'qwen2.5:0.5b':
            st.caption('Компактная модель для проверки. Для сложных вопросов лучше Qwen 3B или больше.')
    if st.button('Проверить подключение', use_container_width=True):
        st.rerun()
    with st.expander('Настройки поиска'):
        k = st.slider('Количество фрагментов', 1, 6, 4)
        threshold = st.slider('Минимальное сходство', 0.0, 1.0, 0.80, 0.01)
        st.caption('Это сходство текстов, а не вероятность правильного ответа. Порог нужно подобрать по контрольным вопросам.')
    st.caption('Локальное приложение · Python / LangChain')

if 'notice' in st.session_state:
    st.success(st.session_state.pop('notice'))
docs = engine.db.documents(course)
ready = [d for d in docs if d['state'] == 'ready']

if page == 'Помощник':
    st.markdown('<div class="hero-label">ПОМОЩНИК ПО УЧЕБНЫМ МАТЕРИАЛАМ</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Разберёмся в теме вместе</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-desc">Задавайте вопросы по лекциям. StudyAI найдёт подходящие фрагменты и составит объяснение с источниками.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric('Курс', names[course])
    b.metric('Документов', len(ready))
    c.metric('Фрагментов', sum(d['chunks'] for d in ready))
    st.divider()
    history = engine.db.history(course)
    if not ready:
        st.info('Начните с раздела «Материалы»: загрузите лекцию или добавьте пример по базам данных.')
    if model_error or not models:
        with st.expander('Как включить ответы нейросети', expanded=True):
            st.write('Установите и запустите Ollama, затем загрузите модель:')
            st.code('ollama pull qwen2.5:3b', language='bash')
            st.link_button('Скачать Ollama', 'https://ollama.com/download')
            st.caption('Индексация и поиск по материалам доступны отдельно от генерации ответов.')
    if not history:
        st.markdown('#### Что можно спросить')
        suggestions = ['Зачем нужна нормализация базы данных?', 'Чем первичный ключ отличается от внешнего?', 'Что означает ACID?']
        columns = st.columns(3)
        for col, question in zip(columns, suggestions):
            if col.button(question, use_container_width=True, disabled=not ready or not models):
                st.session_state.pending_question = question
    for item in history:
        with st.chat_message('user'):
            st.write(item['question'])
        with st.chat_message('assistant'):
            st.markdown(item['answer'])
            st.caption(f'{item["mode"]} · {item["elapsed"]:.1f} с')
            show_sources(item['sources'], f'message-{item["id"]}')
    question = st.chat_input('Спросите по материалам выбранного курса…', max_chars=2000,
                             disabled=not ready or not models)
    question = question or st.session_state.pop('pending_question', None)
    if question:
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Ищу в лекциях и готовлю объяснение…'):
                    engine.ask(course, question, model, k, threshold)
                st.rerun()
            except Exception as exc:
                fail(exc)
    if history:
        left, right = st.columns([1, 2])
        left.download_button('Скачать историю', json.dumps(history, ensure_ascii=False, indent=2),
                             file_name='StudyAI-dialog.json', mime='application/json')
        with right.expander('Очистить историю курса'):
            if st.checkbox('Удалить все сообщения этого курса', key='confirm-history'):
                if st.button('Очистить историю'):
                    engine.db.clear_history(course)
                    st.rerun()

elif page == 'Материалы':
    st.markdown('<div class="hero-label">БАЗА ЗНАНИЙ КУРСА</div>', unsafe_allow_html=True)
    st.title('Учебные материалы')
    st.write('Загрузите лекции, учебники или методические пособия. Поиск будет работать только в выбранном курсе.')
    with st.form('upload', clear_on_submit=True):
        files = st.file_uploader('Добавить документы', type=['pdf', 'docx', 'txt'], accept_multiple_files=True)
        st.caption('До 20 МБ на файл. Для PDF нужен текстовый слой. Первый запуск E5 скачает модель из Hugging Face.')
        submit = st.form_submit_button('Обработать документы', type='primary')
    if submit:
        if not files:
            st.warning('Сначала выберите файлы.')
        else:
            progress = st.progress(0, text='Подготовка…')
            for i, file in enumerate(files):
                try:
                    with st.spinner(f'Обрабатываю {file.name}…'):
                        result = engine.ingest(course, file.name, file.getvalue())
                    st.success(f'{result["name"]}: ' + ('уже есть в базе' if result['duplicate'] else f'{result["chunks"]} фрагментов готовы'))
                except Exception as exc:
                    fail(exc)
                progress.progress((i + 1) / len(files), text=f'Обработано {i+1} из {len(files)}')
            docs = engine.db.documents(course)
    if not docs:
        st.markdown('#### Попробуйте на учебном примере')
        st.write('Короткая лекция о ключах, нормализации, SQL и транзакциях.')
        if st.button('Добавить пример «Базы данных»'):
            try:
                with st.spinner('Подготавливаю пример и модель поиска…'):
                    engine.ingest(course, 'Базы данных — пример.txt', (ROOT / 'examples' / 'databases.txt').read_bytes())
                st.session_state.notice = 'Пример добавлен. Перейдите к помощнику или попробуйте поиск ниже.'
                st.rerun()
            except Exception as exc:
                fail(exc)
    labels = {'ready': 'Готов к поиску', 'failed': 'Требует внимания', 'indexing': 'Обработка', 'deleting': 'Удаление'}
    for doc in docs:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f'**{doc["name"]}**')
            left.caption(f'{labels.get(doc["state"], doc["state"])} · {doc["chunks"]} фрагментов')
            if doc['error']:
                left.warning(doc['error'])
            if Path(doc['path']).is_file():
                right.download_button('Скачать', Path(doc['path']).read_bytes(), file_name=doc['name'], key=f'dl-{doc["id"]}')
            with st.expander('Удаление документа'):
                st.caption('Документ исчезнет из поиска. Фрагменты в старых ответах останутся в истории.')
                if st.checkbox('Подтверждаю удаление', key=f'confirm-{doc["id"]}'):
                    if st.button('Удалить документ', key=f'delete-{doc["id"]}'):
                        try:
                            engine.delete(course, doc['id'])
                            st.rerun()
                        except Exception as exc:
                            fail(exc)
    st.divider()
    st.subheader('Поиск фрагментов')
    st.caption('Работает без Qwen. Позволяет проверить, что именно находит RAG.')
    with st.form('search'):
        search = st.text_input('Что найти в материалах?', max_chars=2000)
        go = st.form_submit_button('Найти', disabled=not any(d['state'] == 'ready' for d in docs))
    if go:
        try:
            with st.spinner('Ищу подходящие фрагменты…'):
                sources = engine.retrieve(course, search, k, threshold)
            if sources:
                show_sources(sources)
            else:
                st.info('Подходящие фрагменты не найдены. Уточните вопрос или проверьте порог сходства.')
        except Exception as exc:
            fail(exc)

elif page == 'Эксперимент':
    st.markdown('<div class="hero-label">ИССЛЕДОВАНИЕ КАЧЕСТВА</div>', unsafe_allow_html=True)
    st.title('С RAG и без RAG')
    st.write('Одна модель и один вопрос. Сравните ответ по лекциям с ответом на основе знаний модели.')
    st.caption('Время включает поиск и генерацию. Первый запрос может быть медленнее из-за загрузки моделей. Эти результаты не являются автоматической оценкой правильности.')
    with st.form('experiment'):
        experiment_question = st.text_area('Контрольный вопрос', 'Что такое нормализация базы данных?', max_chars=2000)
        run = st.form_submit_button('Сравнить ответы', type='primary', disabled=not ready or not models)
    if run:
        results = {}
        for use_rag, key in [(True, 'rag'), (False, 'baseline')]:
            try:
                with st.spinner('Готовлю ответ ' + ('с материалами…' if use_rag else 'без материалов…')):
                    results[key] = engine.ask(course, experiment_question, model, k, threshold, use_rag)
            except Exception as exc:
                fail(exc)
        st.session_state[f'experiment-{course}'] = results
    result = st.session_state.get(f'experiment-{course}', {})
    for col, key, title in zip(st.columns(2), ['rag', 'baseline'], ['С материалами курса', 'Без материалов курса']):
        with col:
            st.subheader(title)
            if key in result:
                st.write(result[key]['answer'])
                st.caption(f'{result[key]["elapsed"]:.1f} с')
                show_sources(result[key]['sources'], f'experiment-{key}')
    if result:
        st.download_button('Скачать результаты сравнения', json.dumps({'results': result}, ensure_ascii=False, indent=2),
                           file_name='StudyAI-experiment.json', mime='application/json')
    st.markdown('#### Что оценить вручную')
    st.write('Правильность объяснения, соответствие лекции, корректность источников и поведение на вопросе, которого нет в материалах.')

else:
    st.title('Как работает StudyAI')
    st.markdown('''
**Подготовка материалов**

1. Извлекаем текст из PDF, DOCX или TXT и сохраняем страницу или абзац.
2. Делим текст на фрагменты до 380 токенов с пересечением в 60 токенов.
3. E5 создаёт нормализованные векторы с префиксом `passage:`.
4. ChromaDB сохраняет векторы, текст и сведения об источниках.

**Ответ на вопрос**

1. E5 превращает вопрос с префиксом `query:` в вектор.
2. ChromaDB ищет похожие фрагменты в выбранном курсе.
3. LangChain передаёт вопрос и найденные фрагменты в Qwen через Ollama.
4. Вы видите объяснение и исходные фрагменты для проверки.

**Границы возможностей**

Модель может ошибаться. Источники под ответом — найденные фрагменты, а не автоматическое доказательство каждого утверждения. Если подходящих фрагментов нет, генерация не запускается. Если фрагменты найдены, модель всё равно должна оценить достаточность контекста.

Сканированные PDF требуют предварительного OCR. Приложение рассчитано на одного пользователя на локальном компьютере. Курсы разделяют область поиска, но не являются системой разграничения прав доступа.

После загрузки зависимостей и моделей документы обрабатываются локально. Для строгого автономного режима установите `STUDYAI_OFFLINE=1`.
''')
    st.caption('Авторы проекта: Габуния Г. Т., Сапожникова Е. А.')
