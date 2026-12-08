"""Download E5 before an offline demonstration: python prepare_models.py."""
import os
from pathlib import Path
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
from studyai.embeddings import E5Embeddings
root = Path(os.getenv('STUDYAI_DATA_DIR', Path(__file__).parent / 'data'))
print('Загрузка multilingual-e5-small. Первый запуск требует интернета…')
model = E5Embeddings(root / 'models')
print('Готово. Размер вектора:', len(model.embed_query('Проверка поиска')))
