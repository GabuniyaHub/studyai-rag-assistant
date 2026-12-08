from io import BytesIO
from types import SimpleNamespace
import math
import pytest
from langchain_core.embeddings import Embeddings
from studyai.documents import extract
from studyai.engine import Engine, NO_DATA, context_for
from studyai.storage import Storage


class TestEmbeddings(Embeddings):
    __test__ = False
    model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kw: text.split()))

    def vector(self, text):
        words = ['нормализац', 'ключ', 'транзакц', 'фотосинтез']
        values = [float(w in text.lower()) for w in words] + [0.1]
        norm = math.sqrt(sum(x*x for x in values))
        return [v/norm for v in values]

    def embed_documents(self, texts):
        return [self.vector(t) for t in texts]

    def embed_query(self, text):
        return self.vector(text)


@pytest.fixture
def engine(tmp_path):
    return Engine(tmp_path, embeddings=TestEmbeddings())


def test_ingest_course_isolation_deduplicate_delete_and_persist(engine):
    first = engine.db.courses()[0]['id']
    engine.db.create_course('Биология')
    second = engine.db.courses()[1]['id']
    data = 'Нормализация уменьшает избыточность данных.'.encode()
    result = engine.ingest(first, '../../lecture.txt', data)
    assert result['chunks'] == 1
    assert engine.ingest(first, 'same.txt', data)['duplicate']
    assert len(engine.db.documents(first)) == 1
    found = engine.retrieve(first, 'Для чего нужна нормализация?', min_similarity=0.5)
    assert found and found[0]['name'] == 'lecture.txt'
    assert not engine.retrieve(second, 'нормализация', min_similarity=0)
    engine.ingest(second, 'bio.txt', 'Фотосинтез происходит в хлоропластах.'.encode())
    assert not engine.retrieve(first, 'фотосинтез', min_similarity=0.5)
    assert Storage(engine.db.path).documents(first)[0]['state'] == 'ready'
    doc = engine.db.documents(first)[0]
    with pytest.raises(ValueError):
        engine.delete(second, doc['id'])
    engine.delete(first, doc['id'])
    assert not engine.db.documents(first)
    assert not engine.retrieve(first, 'нормализация', min_similarity=0)
    assert not engine.store._collection.get(where={'doc_id': doc['id']})['ids']


def test_no_context_never_calls_model_and_history_is_isolated(engine, monkeypatch):
    course = engine.db.courses()[0]['id']
    monkeypatch.setattr(engine, 'generate', lambda *args: pytest.fail('LLM must not run'))
    result = engine.ask(course, 'Что такое нормализация?', 'not-installed')
    assert result['answer'] == NO_DATA
    assert not result['sources']
    assert engine.db.history(course)[0]['answer'] == NO_DATA
    engine.db.create_course('Другой курс')
    assert engine.db.history(engine.db.courses()[1]['id']) == []
    engine.db.clear_history(course)
    assert not engine.db.history(course)


def test_rag_receives_sources_and_baseline_does_not(engine, monkeypatch):
    course = engine.db.courses()[0]['id']
    engine.ingest(course, 'lecture.txt', 'Нормализация уменьшает избыточность.'.encode())
    seen = []
    def generate(q, sources, model, use_rag):
        seen.append((sources, use_rag))
        return 'Объяснение [1]'
    monkeypatch.setattr(engine, 'generate', generate)
    rag = engine.ask(course, 'нормализация', 'test', min_similarity=0.5)
    base = engine.ask(course, 'нормализация', 'test', use_rag=False)
    assert seen[0][0] and seen[0][1]
    assert seen[1] == ([], False)
    assert rag['sources'] and not base['sources']
    assert '[1]' in context_for(rag['sources'])


def test_failed_index_does_not_become_searchable(engine, monkeypatch):
    course = engine.db.courses()[0]['id']
    monkeypatch.setattr(engine.store, 'add_documents', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('disk error')))
    with pytest.raises(RuntimeError):
        engine.ingest(course, 'broken.txt', 'Нормализация данных.'.encode())
    doc = engine.db.documents(course)[0]
    assert doc['state'] == 'failed'
    assert not engine.retrieve(course, 'нормализация', min_similarity=0)
    engine.delete(course, doc['id'])
    assert not engine.db.documents(course)


def test_pdf_pages_docx_tables_and_txt_encodings():
    import pymupdf
    from docx import Document
    pdf = pymupdf.open()
    pdf.new_page().insert_text((50, 50), 'First page about databases')
    pdf.new_page().insert_text((50, 50), 'Second page about keys')
    parts = extract('lecture.pdf', pdf.tobytes())
    assert [p.metadata['page'] for p in parts] == [1, 2]
    pdf.close()
    doc = Document()
    doc.add_paragraph('Определение нормализации')
    doc.add_table(rows=1, cols=1).cell(0, 0).text = 'Табличный текст'
    output = BytesIO()
    doc.save(output)
    parts = extract('lecture.docx', output.getvalue())
    assert len(parts) == 2 and parts[1].metadata['location'] == 'Таблица 1'
    assert extract('lecture.txt', 'Нормализация'.encode('cp1251'))[0].page_content == 'Нормализация'
    assert extract('lecture.txt', 'Нормализация'.encode('utf-16'))[0].page_content == 'Нормализация'
    with pytest.raises(ValueError):
        extract('bad.exe', b'x')
    with pytest.raises(ValueError):
        extract('empty.txt', b'')
    with pytest.raises(ValueError):
        extract('bad.pdf', b'not a pdf')


def test_blank_scan_rejected():
    import pymupdf
    pdf = pymupdf.open()
    pdf.new_page()
    with pytest.raises(ValueError, match='OCR'):
        extract('scan.pdf', pdf.tobytes())
    pdf.close()


def test_empty_and_overlong_questions(engine):
    course = engine.db.courses()[0]['id']
    for value in (' ', 'x' * 2001):
        with pytest.raises(ValueError):
            engine.ask(course, value, 'test')


def test_streamlit_navigation_without_models(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    monkeypatch.setenv('STUDYAI_DATA_DIR', str(tmp_path / 'ui'))
    monkeypatch.setattr(Engine, 'models', lambda self: ([], 'Ollama недоступна'))
    at = AppTest.from_file(str(Path(__file__).parents[1] / 'app.py'), default_timeout=30).run()
    assert not at.exception
    assert at.chat_input[0].disabled
    for page in ['Материалы', 'Эксперимент', 'Как это работает', 'Помощник']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
