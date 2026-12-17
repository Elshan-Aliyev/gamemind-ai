"""Offline tests for Member 4's SQLite contract; no Groq API key is required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import db


class DatabaseContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.patch_path = patch.object(
            db, "DB_PATH", Path(self.temporary_dir.name) / "test.db"
        )
        self.patch_path.start()

    def tearDown(self):
        self.patch_path.stop()
        self.temporary_dir.cleanup()

    def test_initialize_twice_is_safe(self):
        db.init_db()
        db.init_db()
        self.assertTrue(db.get_db_path().exists())

    def test_graph_save_contract_and_read_back(self):
        id_ = db.save_run(
            "Who developed Hades?",
            "Supergiant Games [S1]",
            [{"name": "Hades", "url": "https://rawg.io/games/hades", "text": "Developer: Supergiant Games"}],
            {"accuracy": 5, "relevance": 4, "completeness": 5, "passed": True},
            "approved",
        )
        self.assertGreater(id_, 0)
        rows = db.get_recent_runs()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer"], "Supergiant Games [S1]")
        self.assertEqual(rows[0]["sources"][0]["name"], "Hades")
        self.assertEqual(rows[0]["scores"]["accuracy"], 5)
        self.assertEqual(rows[0]["status"], "approved")

    def test_recent_run_limit(self):
        for i in range(4):
            db.save_run(f"Q{i}", "A", [], {}, "unconfirmed")
        rows = db.get_recent_runs(limit=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["question"], "Q3")

    def test_lessons_save_and_dedupe(self):
        self.assertTrue(db.save_lesson("Cite factual claims"))
        self.assertFalse(db.save_lesson("cite factual claims"))
        self.assertEqual(db.get_lessons(), ["Cite factual claims"])

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            db.save_run(" ", "A", [], {}, "approved")
        with self.assertRaises(ValueError):
            db.save_lesson(" ")
        with self.assertRaises(ValueError):
            db.get_recent_runs(days=-1)

    def test_no_sql_injection_from_question(self):
        dangerous = "x'); DROP TABLE research_runs; --"
        db.save_run(dangerous, "Answer", [], {}, "approved")
        self.assertEqual(db.get_recent_runs()[0]["question"], dangerous)
        db.save_run("Second", "Answer", [], {}, "approved")
        self.assertEqual(len(db.get_recent_runs()), 2)


if __name__ == "__main__":
    unittest.main()
