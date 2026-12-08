"""Extraction preserves PDF page numbers and DOCX/TXT paragraph locations."""
from io import BytesIO
from pathlib import Path
from langchain_core.documents import Document

MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 2_000_000


def extract(name: str, data: bytes) -> list[Document]:
    if not data:
        raise ValueError('Файл пуст.')
    if len(data) > MAX_BYTES:
        raise ValueError('Размер файла превышает 20 МБ.')
    ext = Path(name).suffix.lower()
    result = []
    if ext == '.pdf':
        import pymupdf
        try:
            with pymupdf.open(stream=data, filetype='pdf') as pdf:
                if pdf.needs_pass:
                    raise ValueError('PDF защищён паролем. Загрузите файл без пароля.')
                total = 0
                for index, page in enumerate(pdf):
                    value = page.get_text('text').strip()
                    total += len(value)
                    if total > MAX_CHARS:
                        raise ValueError('Документ слишком большой. Разделите его на части.')
                    if value:
                        result.append(Document(page_content=value, metadata={'location': f'Страница {index + 1}', 'page': index + 1}))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('Не удалось прочитать PDF. Проверьте целостность файла.') from exc
    elif ext == '.docx':
        import zipfile
        from docx import Document as WordDocument
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 60 * 1024 * 1024:
                    raise ValueError('Распакованный DOCX слишком большой.')
            doc = WordDocument(BytesIO(data))
            parts = []
            for i, para in enumerate(doc.paragraphs, 1):
                if para.text.strip():
                    parts.append((para.text.strip(), f'Абзац {i}'))
            for i, table in enumerate(doc.tables, 1):
                value = '\n'.join(' | '.join(c.text for c in row.cells) for row in table.rows)
                if value.strip():
                    parts.append((value, f'Таблица {i}'))
            if sum(len(t) for t, _ in parts) > MAX_CHARS:
                raise ValueError('Документ слишком большой. Разделите его на части.')
            result = [Document(page_content=t, metadata={'location': loc}) for t, loc in parts]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('Не удалось прочитать DOCX. Формат DOC не поддерживается.') from exc
    elif ext == '.txt':
        value = None
        encodings = ('utf-16',) if data.startswith((b'\xff\xfe', b'\xfe\xff')) else ('utf-8-sig', 'cp1251')
        for encoding in encodings:
            try:
                value = data.decode(encoding)
                if '\x00' in value:
                    value = None
                    continue
                break
            except UnicodeError:
                continue
        if value is None:
            raise ValueError('Не удалось определить кодировку. Сохраните TXT в UTF-8.')
        if len(value) > MAX_CHARS:
            raise ValueError('Документ слишком большой. Разделите его на части.')
        result = [Document(page_content=t.strip(), metadata={'location': f'Абзац {i}'})
                  for i, t in enumerate(value.split('\n\n'), 1) if t.strip()]
    else:
        raise ValueError('Поддерживаются только PDF, DOCX и TXT.')
    if not result:
        raise ValueError('Текст не найден. Для сканированного PDF сначала выполните OCR.')
    return result
