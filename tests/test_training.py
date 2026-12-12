"""Tiny offline CPU runs. No repository data or pretrained checkpoints."""

import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch dependency not installed") from exc

from dashboard import server
from scripts import train_subtitles_transformer as training


class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patched = patch.object(training, "ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.corpus = self.root / "text"
        self.corpus.mkdir()
        (self.corpus / "tiny.txt").write_text("Bonjour la lune. " * 20, encoding="utf-8")
        self.runs = self.root / "runs"
        self.run_dir = self.runs / "tiny"
        self.config = training.Config(
            device="cpu", batch_size=2, block_size=8, embed_dim=8,
            num_heads=2, num_layers=1, ff_hidden_dim=16, vocab_size=512,
            max_steps=2, eval_interval=1, eval_batches=1, sample_interval=1,
            sample_max_new_tokens=2, sample_top_k=0, run_name="tiny",
            data_dir=self.corpus, log_dir=self.runs,
        )

    def test_pca_and_parameter_counts_do_not_change_or_double_count_tied_weights(self):
        model = training.TinyTransformerLM(self.config)
        original = model.tok_embed.weight.detach().clone()
        training._pca_projection(model.tok_embed.weight)
        self.assertTrue(torch.equal(original, model.tok_embed.weight))
        summary = training.summarise_model(model)
        parts = summary["blocks"] + summary["encoder_layers"]
        self.assertEqual(sum(block["params"] for block in parts), summary["total_params"])

    def test_odd_embedding_dimensions_and_byte_vocabulary(self):
        self.assertEqual(tuple(training.PositionalEncoding(9, 8).pos_encoding.shape), (1, 8, 9))
        self.config.vocab_size = 128
        with self.assertRaises(ValueError):
            training.TinyTransformerLM(self.config)

    def test_small_split_does_not_evaluate_on_training_bytes_or_drop_partial_batches(self):
        data = training.SubtitleDataModule(self.config)
        with patch.object(training.SubtitleCorpus, "to_tensor", return_value=torch.arange(20)):
            data.setup()
        self.assertTrue(set(data.train_loader.dataset.data.tolist()).isdisjoint(data.val_loader.dataset.data.tolist()))
        self.assertGreater(len(data.val_loader), 0)
        self.assertEqual(sum(src.size(0) for src, _, _ in data.train_loader), len(data.train_loader.dataset))

    def test_too_short_corpus_leaves_no_phantom_running_job(self):
        (self.corpus / "tiny.txt").write_text("short")
        with self.assertRaises(ValueError):
            training.SubtitleTrainer(self.config).run()
        self.assertFalse((self.run_dir / "metadata.json").exists())

    def test_cpu_training_sample_chat_and_resume(self):
        trainer = training.SubtitleTrainer(self.config)
        trainer.run()
        path = self.run_dir / "checkpoint.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["step"], 2)
        runner = server.ModelRunner(path, "cpu")
        self.assertEqual(runner.generate("É", 3, 0.8, 0)["tokens_generated"], 3)
        # Force a non-byte class to win. Generation must still sample valid bytes.
        def logits(tokens):
            result = torch.zeros((1, tokens.size(1), 512))
            result[..., 400] = 100
            result[..., ord("A")] = 50
            return result

        with patch.object(runner.model, "forward", side_effect=logits):
            self.assertEqual(runner.generate("É", 2, 1, 1)["generated_text"], "AA")
        with patch.object(trainer.model, "forward", side_effect=logits):
            self.assertTrue(trainer.sample_text().endswith("AA"))

        args = ["train", "--resume-run-dir", str(self.run_dir), "--max-steps", "3"]
        with patch.object(sys, "argv", args):
            resumed = training.SubtitleTrainer(training.parse_args())
        self.assertEqual(resumed.start_step, 2)
        self.assertEqual(resumed.cfg.embed_dim, 8)
        resumed.run()
        meta = json.loads((self.run_dir / "metadata.json").read_text())
        self.assertEqual(meta["completed_steps"], 3)
        records = list(server.read_records(self.run_dir / "metrics.jsonl"))
        self.assertEqual([r["step"] for r in records if r["split"] == "train"], [1, 2, 3])
        self.assertTrue(all(r["loss"] > 0 for r in records if r["split"] == "val"))

    def test_flask_training_and_resume_use_the_selected_run_and_enforce_new_steps(self):
        def wait_until_idle():
            until = time.monotonic() + 15
            while time.monotonic() < until:
                job = client.get("/train/status").json
                if job["status"] != "running":
                    self.assertEqual(job["status"], "completed", job.get("message"))
                    return job["details"]["step"]
                time.sleep(0.02)
            self.fail("Training did not finish in time")

        config = training.config_to_dict(self.config)
        with patch.multiple(server, RUNS_ROOT=self.runs, DATA_CLEAN_ROOT=self.root / "clean",
                            DATA_HISTORY_DIR=self.root / "history", TOKENIZER_DEFAULT_OUTPUT=self.root / "tokens"):
            app = server.create_app(server.ServerConfig("127.0.0.1", 8000, None, None, "cpu", 2, 0.8, 0))
            client = app.test_client()
            self.assertEqual(client.post("/train", json={"config": config}).status_code, 200)
            self.assertEqual(wait_until_idle(), 2)
            self.assertEqual(client.post("/train", json={"config": config}).status_code, 409)
            self.assertEqual(client.get("/metadata").json["current_run_path"], str(self.run_dir))
            for invalid in ({"run": 1}, {"run": "tiny", "checkpoint": True},
                            {"run": "tiny", "max_steps": 2}, {"run": "tiny", "max_steps": 3.5}):
                self.assertEqual(client.post("/train/resume", json=invalid).status_code, 400)
            response = client.post("/train/resume", json={"run": "tiny", "max_steps": 3})
            self.assertEqual(response.status_code, 200, response.json)
            self.assertEqual(wait_until_idle(), 3)
            chat = client.post("/chat", json={"run": str(self.run_dir), "prompt": "Bonjour"})
            self.assertEqual(chat.json["tokens_generated"], 2)

    def test_stop_keeps_a_resumable_checkpoint(self):
        stop = Event()

        def request_stop(update):
            if update.get("step") == 1:
                stop.set()

        trainer = training.SubtitleTrainer(self.config, progress_callback=request_stop, stop_event=stop)
        trainer.run()
        meta = json.loads((self.run_dir / "metadata.json").read_text())
        self.assertEqual(meta["status"], "stopped")
        self.assertEqual(training.load_checkpoint(Path(meta["run_checkpoint"]))["step"], 1)

    def test_duplicate_run_and_missing_resume_never_replace_previous_data(self):
        self.run_dir.mkdir(parents=True)
        original = self.run_dir / "metrics.jsonl"
        original.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            training.SubtitleTrainer(self.config).run()
        self.config.resume_run_dir = self.run_dir
        with self.assertRaises(FileNotFoundError):
            training.SubtitleTrainer(self.config)
        self.assertEqual(original.read_text(), "unchanged")

    def test_interrupted_checkpoint_save_keeps_previous_file(self):
        path = self.root / "checkpoint.pt"
        path.write_bytes(b"old")
        with patch.object(torch, "save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            training.save_checkpoint(path, {"step": 2})
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual(list(self.root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
