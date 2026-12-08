"""The same normalized E5 encoder is used for queries and passages."""
import os
from threading import RLock
from langchain_core.embeddings import Embeddings

MODEL_NAME = 'intfloat/multilingual-e5-small'


class E5Embeddings(Embeddings):
    def __init__(self, cache_folder, local_only=False):
        self.cache_folder = str(cache_folder)
        self.local_only = local_only
        self._model = None
        self._lock = RLock()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(MODEL_NAME, cache_folder=self.cache_folder,
                                                 local_files_only=self.local_only, device='cpu')
                self._model.max_seq_length = 512
            return self._model

    def embed_documents(self, texts):
        with self._lock:
            return self.model.encode(['passage: ' + t for t in texts],
                                     normalize_embeddings=True, batch_size=32,
                                     show_progress_bar=False).tolist()

    def embed_query(self, text):
        with self._lock:
            return self.model.encode(['query: ' + text], normalize_embeddings=True,
                                     show_progress_bar=False)[0].tolist()
