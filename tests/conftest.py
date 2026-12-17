"""Shared offline fixtures: temporary SQLite DB and a deterministic embedding."""
import hashlib

import pytest

import db


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Point db.py at an empty temporary database for one test."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.sqlite3")
    db.init_db()
    return db.DB_PATH


class FakeEmbedding:
    """Bag-of-words hash embedding (unit length) so tests need no model download."""

    def __call__(self, input):
        out = []
        for text in input:
            vec = [0.0] * 64
            for word in text.lower().replace(".", " ").replace("?", " ").split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out

    @staticmethod
    def name():
        return "fake-hash"

    def embed_query(self, input):
        return self(input)

    def get_config(self):
        return {}

    def is_legacy(self):
        return False


@pytest.fixture
def fake_embedding():
    return FakeEmbedding()
