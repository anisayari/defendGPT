import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import clean_vtt


class SubtitleTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "raw"
        self.source.mkdir()
        self.target = Path(work.name) / "clean"

    def test_selected_directories_only_and_vtt_metadata(self):
        source_file = self.source / "captions.VTT"
        source_file.write_text("""\ufeffWEBVTT
Kind: captions
Language: fr

NOTE production
commentaire à ignorer

STYLE
::cue { color: lime }

REGION
id:banner

cue-id
00:00.000 --> 00:01.100 align:start
<v A>Bonjour &amp; bienvenue</v>

2
00:00:01.100 --> 00:00:04.500
Bonjour &amp; bienvenue
[Musique]
2026
NOTEBOOK
&lt;texte&gt;
""", encoding="utf-8", newline="\r\n")
        with patch.object(clean_vtt, "convert_all_sources") as pipeline, redirect_stdout(io.StringIO()):
            clean_vtt.main(["--source-dir", str(self.source), "--target-dir", str(self.target)])
        pipeline.assert_not_called()
        self.assertTrue(source_file.is_file())
        self.assertEqual((self.target / "captions.txt").read_text(encoding="utf-8"),
                         "Bonjour & bienvenue\n2026\nNOTEBOOK\n<texte>\n")

    def test_no_content_does_not_create_blank_training_line(self):
        path = self.source / "silent.vtt"
        path.write_text("WEBVTT\n\n00:00.000 --> 00:01.000\n[Music]\n")
        self.assertEqual(clean_vtt.convert_file(path, self.target).read_bytes(), b"")

    def test_metadata_only_and_legacy_plain_text(self):
        self.assertEqual(list(clean_vtt.spoken_lines("WEBVTT\n\nNOTE\nprivate note")), [])
        self.assertEqual(list(clean_vtt.spoken_lines("legacy\n2026")), ["legacy", "2026"])

    def test_invalid_cli_never_runs_the_global_pipeline(self):
        with patch.object(clean_vtt, "convert_all_sources") as pipeline, redirect_stderr(io.StringIO()):
            for args in (["--source-dir", str(self.source)], ["--target-dir", str(self.target)],
                         ["--source-dir", str(self.target), "--target-dir", str(self.source)]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as ex:
                    clean_vtt.main(args)
                self.assertEqual(ex.exception.code, 2)
        pipeline.assert_not_called()
