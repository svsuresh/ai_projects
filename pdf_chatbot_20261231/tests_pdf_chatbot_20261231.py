"""Focused unit tests for PDF chatbot helpers. Run: python -m unittest -v"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import pdf_chatbot_security_hardened as app


class TestTextAndRetrievalHelpers(unittest.TestCase):
    def test_normalize_text(self):
        self.assertEqual(app.normalize_text("  hello\t world\n\n\nthere\x00 "), "hello world\n\nthere")

    def test_chunking_preserves_page_metadata(self):
        chunks = app.create_chunks([{"page": 7, "text": "one two three four five six"}], chunk_size=4, overlap=1)
        self.assertEqual([c["page"] for c in chunks], [7, 7])
        self.assertEqual(chunks[0]["text"], "one two three four")
        self.assertEqual(chunks[1]["text"], "four five six")

    def test_chunking_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            app.create_chunks([], chunk_size=5, overlap=5)

    def test_bm25_prefers_matching_document(self):
        scores = app.bm25_scores("invoice number 123", ["general introduction", "invoice number 123"])
        self.assertGreater(float(scores[1]), float(scores[0]))

    def test_ollama_remote_host_requires_opt_in(self):
        with patch.dict(os.environ, {"OLLAMA_ALLOW_REMOTE": "false"}, clear=False):
            with self.assertRaises(ValueError):
                app.validate_ollama_url("http://example.com:11434")

    def test_vectorized_retrieval_combines_dense_and_keyword_scores(self):
        chunks = [
            {"document_id": "d1", "page": 1, "text": "unrelated gardening notes", "embedding": np.array([0.0, 1.0])},
            {"document_id": "d1", "page": 2, "text": "invoice number 12345 total due", "embedding": np.array([1.0, 0.0])},
        ]
        with patch.object(app, "generate_embedding", return_value=np.array([1.0, 0.0])):
            results = app.retrieve_chunks("invoice number 12345", chunks, top_k=1)
        self.assertEqual(results[0]["page"], 2)
        self.assertIn("rank_score", results[0])

    def test_ollama_loopback_allowed(self):
        self.assertEqual(app.validate_ollama_url("http://127.0.0.1:11434"), "http://127.0.0.1:11434")


class TestSQLiteIsolation(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.old_db = app.DB_PATH
        app.DB_PATH = Path(self.tempdir.name) / "test.sqlite3"
        app.init_db()

    def tearDown(self):
        app.DB_PATH = self.old_db
        self.tempdir.cleanup()

    def test_embedding_cache_avoids_repeated_ollama_calls(self):
        payload = {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}
        with patch.object(app, "ollama_post", return_value=payload) as mocked:
            first = app.generate_embeddings(["alpha", "beta"])
            second = app.generate_embeddings(["alpha", "beta"])
        self.assertEqual(len(first), 2)
        self.assertTrue(np.allclose(first[0], second[0]))
        mocked.assert_called_once()

    def test_session_scoped_documents(self):
        with app.get_db() as db:
            db.execute(
                "INSERT INTO documents(session_id, document_id, name, content_hash) VALUES (?, ?, ?, ?)",
                ("session-a", "doc-a", "a.pdf", "hash-a"),
            )
            db.execute(
                "INSERT INTO documents(session_id, document_id, name, content_hash) VALUES (?, ?, ?, ?)",
                ("session-b", "doc-b", "b.pdf", "hash-b"),
            )
        self.assertEqual([d["name"] for d in app.list_documents("session-a")], ["a.pdf"])
        app.clear_session_documents("session-a")
        self.assertEqual(app.list_documents("session-a"), [])
        self.assertEqual([d["name"] for d in app.list_documents("session-b")], ["b.pdf"])


if __name__ == "__main__":
    unittest.main()
