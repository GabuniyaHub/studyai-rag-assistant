"""Persistent registry. Every operation opens its own SQLite connection."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path


class Storage:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS courses (
                    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, course_id TEXT NOT NULL REFERENCES courses(id),
                    name TEXT NOT NULL, sha TEXT NOT NULL, path TEXT NOT NULL,
                    state TEXT NOT NULL, chunks INTEGER DEFAULT 0,
                    error TEXT DEFAULT '', created TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(course_id, sha));
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    course_id TEXT NOT NULL REFERENCES courses(id),
                    question TEXT NOT NULL, answer TEXT NOT NULL,
                    sources TEXT NOT NULL, mode TEXT NOT NULL,
                    elapsed REAL NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            ''')
            if not db.execute('SELECT 1 FROM courses LIMIT 1').fetchone():
                db.execute('INSERT INTO courses(id,name) VALUES (?,?)',
                           (uuid.uuid4().hex, 'Базы данных'))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def courses(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM courses ORDER BY created, rowid')]

    def create_course(self, name):
        name = name.strip()
        if not name or len(name) > 80:
            raise ValueError('Название курса должно содержать от 1 до 80 символов.')
        with self.connect() as db:
            try:
                db.execute('INSERT INTO courses(id,name) VALUES (?,?)', (uuid.uuid4().hex, name))
            except sqlite3.IntegrityError as exc:
                raise ValueError('Курс с таким названием уже существует.') from exc

    def documents(self, course):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                'SELECT * FROM documents WHERE course_id=? ORDER BY created DESC, rowid DESC', (course,))]

    def document(self, doc_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM documents WHERE id=?', (doc_id,)).fetchone()
            return dict(row) if row else None

    def duplicate(self, course, sha):
        with self.connect() as db:
            row = db.execute('SELECT * FROM documents WHERE course_id=? AND sha=?', (course, sha)).fetchone()
            return dict(row) if row else None

    def register(self, doc_id, course, name, sha, path):
        with self.connect() as db:
            db.execute('INSERT INTO documents(id,course_id,name,sha,path,state) VALUES (?,?,?,?,?,?)',
                       (doc_id, course, name, sha, str(path), 'indexing'))

    def status(self, doc_id, state, chunks=0, error=''):
        with self.connect() as db:
            db.execute('UPDATE documents SET state=?,chunks=?,error=? WHERE id=?',
                       (state, chunks, error, doc_id))

    def forget(self, doc_id):
        with self.connect() as db:
            db.execute('DELETE FROM documents WHERE id=?', (doc_id,))

    def ready_ids(self, course):
        return [r['id'] for r in self.documents(course) if r['state'] == 'ready']

    def save_answer(self, course, result):
        with self.connect() as db:
            db.execute('''INSERT INTO messages(course_id,question,answer,sources,mode,elapsed)
                       VALUES (?,?,?,?,?,?)''',
                       (course, result['question'], result['answer'],
                        json.dumps(result['sources'], ensure_ascii=False), result['mode'], result['elapsed']))

    def history(self, course, limit=30):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM messages WHERE course_id=? ORDER BY id DESC LIMIT ?',
                              (course, limit)).fetchall()
        items = [dict(r) for r in reversed(rows)]
        for item in items:
            item['sources'] = json.loads(item['sources'])
        return items

    def clear_history(self, course):
        with self.connect() as db:
            db.execute('DELETE FROM messages WHERE course_id=?', (course,))
