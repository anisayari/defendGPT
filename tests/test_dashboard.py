"""Synthetic dashboard flows, including hosts without ML dependencies."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from dashboard import server


class FakeRunner:
    def __init__(self, path, device):
        if path.parent.name == "broken":
            raise ValueError("invalid test checkpoint")
        self.device = device
        self.checkpoint_path = path
        self.cfg = SimpleNamespace(block_size=8, embed_dim=8, num_layers=1, num_heads=1)
        self.summary = {"name": path.parent.name}

    def generate(self, prompt, max_new_tokens, temperature, top_k, context):
        return {"generated_text": self.checkpoint_path.parent.name, "top_k": top_k}


class DashboardTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.clean = root / "clean"
        self.source = root / "raw"
        self.source.mkdir()
        self.runs = root / "runs"
        for name in ("first", "slow", "broken", "empty"):
            run = self.runs / name
            run.mkdir(parents=True)
            if name != "empty":
                (run / "checkpoint.pt").touch()
        fixtures = patch.multiple(
            server, RUNS_ROOT=self.runs, SOURCE_DIR=self.source,
            DATA_ROOT=root / "data", DATA_CLEAN_ROOT=self.clean,
            DATA_HISTORY_DIR=self.clean / "_history", TOKENIZER_DEFAULT_OUTPUT=root / "tokens",
            ModelRunner=FakeRunner,
        )
        fixtures.start()
        self.addCleanup(fixtures.stop)
        self.app = server.create_app(server.ServerConfig("127.0.0.1", 8000, None, None, "cpu", 20, 0.5, 50))
        self.app.testing = True
        self.client = self.app.test_client()

    def select(self, name):
        return self.app.test_client().post("/select", json={"run": name})

    def test_bad_request_does_not_start_a_job(self):
        for endpoint in ("/train", "/train/resume", "/data/prepare", "/tokenizer/train", "/select", "/chat"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.client.post(endpoint).status_code, 400)
                self.assertEqual(self.client.post(endpoint, json=[1]).status_code, 400)
        for payload in ({"task": "unknown"}, {"source_dir": 12}):
            self.assertEqual(self.client.post("/data/prepare", json=payload).status_code, 400)
        self.assertEqual(self.client.get("/data/status").json, {})

    @patch.multiple(server, torch=None, Tokenizer=None)
    def test_without_ml_dependencies_the_catalog_is_still_available(self):
        meta = self.client.get("/metadata").json
        self.assertEqual(len(meta["runs"]), 4)
        self.assertEqual(meta["capabilities"], {"training": False, "tokenizer": False})
        for path in ("/train", "/train/resume", "/tokenizer/train", "/tokenizer/test"):
            self.assertEqual(self.client.post(path, json={}).status_code, 503)

    def test_unavailable_checkpoint_clears_previous_model(self):
        for name in ("broken", "empty"):
            self.assertTrue(self.select("first").json["checkpoint_loaded"])
            self.assertFalse(self.select(name).json["checkpoint_loaded"])
            meta = self.client.get("/metadata").json
            self.assertEqual(meta["current_run"], name)
            self.assertIsNone(meta["model"])
            self.assertEqual(self.client.post("/chat", json={"prompt": "Bonjour"}).status_code, 503)

    def test_slower_selection_cannot_overwrite_a_newer_selection(self):
        entered = Event()
        release = Event()

        def load(path, device):
            if path.parent.name == "slow":
                entered.set()
                if not release.wait(5):
                    raise TimeoutError
            return FakeRunner(path, device)

        with patch.object(server, "ModelRunner", load), ThreadPoolExecutor(1) as pool:
            delayed = pool.submit(self.select, "slow")
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.select("first").json["checkpoint_loaded"])
            finally:
                release.set()
            self.assertEqual(delayed.result(timeout=2).status_code, 409)
        self.assertEqual(self.client.get("/metadata").json["model_summary"], {"name": "first"})
        stale = {"prompt": "Bonjour", "run": str(self.runs / "slow")}
        self.assertEqual(self.client.post("/chat", json=stale).status_code, 409)

    def test_generation_options_are_checked_and_zero_disables_top_k(self):
        self.select("first")
        for extra in ({"max_new_tokens": 1.5}, {"temperature": "nan"}, {"top_k": -1},
                      {"prompt": []}, {"context": 1}, {"prompt": " "}):
            response = self.client.post("/chat", json={"prompt": "Bonjour", **extra})
            self.assertEqual(response.status_code, 400)
        response = self.client.post("/chat", json={"prompt": "Bonjour", "top_k": 0})
        self.assertEqual(response.json, {"generated_text": "first", "top_k": 0})

    def test_partial_jsonl_writes_do_not_break_completed_rows(self):
        run = self.runs / "empty"
        (run / "metadata.json").write_bytes(b"[]")
        (run / "metrics.jsonl").write_bytes(
            b'{"split":"train","step":1}\nfalse\n{"split":"train","loss":NaN}\n'
            b'{"split":"val","step":2}\n{"partial":"\xc3'
        )
        (run / "visuals.jsonl").write_text("".join(json.dumps({"step": step}) + "\n" for step in range(75)))
        self.select("empty")
        self.assertEqual(self.client.get("/metrics").json, {
            "train": [{"split": "train", "step": 1}], "val": [{"split": "val", "step": 2}]
        })
        records = self.client.get("/visuals").json["records"]
        self.assertEqual([row["step"] for row in records], list(range(15, 75)))

    def test_clean_subtitles_writes_to_the_catalog_and_records_completion(self):
        (self.source / "demo.VTT").write_text("WEBVTT\n\n00:00.000 --> 00:01.000\nÇa commence.\n")
        job = server.DataPreparationManager().start("subtitles")
        job._thread.join(3)
        self.assertEqual(job.status, "completed", job.message)
        self.assertEqual((self.clean / "youtube" / "demo.txt").read_text().strip(), "Ça commence.")
        meta = self.client.get("/metadata").json
        self.assertEqual(meta["data_catalog"]["subtitles"]["files"], 1)
        self.assertEqual(meta["data_history"]["subtitles"]["status"], "completed")

    def test_failed_clean_can_be_retried_without_partial_outputs(self):
        (self.source / "demo.vtt").touch()
        collision = self.source / "demo.VTT"
        if collision.exists():
            self.skipTest("case-insensitive filesystem")
        collision.touch()
        manager = server.DataPreparationManager()
        job = manager.start("subtitles")
        job._thread.join(3)
        self.assertEqual(job.status, "failed")
        self.assertFalse((self.clean / "youtube").exists())
        collision.unlink()
        retry = manager.start("subtitles")
        retry._thread.join(3)
        self.assertEqual(retry.status, "completed", retry.message)
        self.assertEqual(server.load_data_history()["subtitles"]["status"], "completed")

    def test_missing_run_checkpoint_never_falls_back_to_another_run(self):
        shared = self.runs / "first" / "checkpoint.pt"
        meta = self.runs / "empty" / "metadata.json"
        meta.write_text(json.dumps({"final_checkpoint": str(shared)}))
        with patch.object(server, "DEFAULT_CHECKPOINT", shared):
            self.assertFalse(self.select("empty").json["checkpoint_loaded"])

    def test_unfinished_catalog_and_empty_subtitle_directory(self):
        for directory in ("fineweb_fr", "oscar_fr"):
            folder = self.clean / directory
            folder.mkdir(parents=True)
            (folder / f"{directory}_1.meta.json").write_bytes(b"[]")
            (folder / f"{directory}_2.meta.json").write_bytes(b'{"kept_docs":"?"}')
        self.assertEqual(self.client.get("/metadata").status_code, 200)
        job = server.DataPreparationManager().start("subtitles")
        job._thread.join(3)
        self.assertEqual(job.status, "failed")
        self.assertIn("VTT", job.message)

    @unittest.skipUnless(server.Tokenizer, "Optional tokenizers dependency not installed")
    def test_tokenizer_uses_the_requested_file_without_silent_fallback(self):
        (self.source / "sample.txt").write_text("Bonjour la lune. " * 4)
        job = server.TokenizerJob()
        job.start({"name": "example", "input_dir": str(self.source), "vocab_size": 300})
        job._thread.join(5)
        self.assertEqual(job.status, "completed", job.message)
        payload = {"text": "Bonjour", "tokenizer_path": "example"}
        result = self.client.post("/tokenizer/test", json=payload)
        self.assertEqual(result.status_code, 200, result.json)
        self.assertTrue(result.json["ids"])
        for path, code in (("deleted", 404), (123, 400)):
            payload["tokenizer_path"] = path
            self.assertEqual(self.client.post("/tokenizer/test", json=payload).status_code, code)

    def test_thread_start_failure_releases_job(self):
        job = server.DataPreparationJob("subtitles")
        with patch("threading.Thread.start", side_effect=RuntimeError("test")), self.assertRaises(RuntimeError):
            job.start()
        self.assertFalse(job.is_running())
        self.assertEqual(job.status, "failed")


if __name__ == "__main__":
    unittest.main()
