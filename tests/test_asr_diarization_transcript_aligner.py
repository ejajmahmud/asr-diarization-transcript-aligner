import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from asr_diarization_transcript_aligner import (
    TranscriptAlignError,
    align_transcript,
    format_timestamp_ms,
)
from asr_diarization_transcript_aligner.cli import main


class TestAsrDiarizationTranscriptAligner(unittest.TestCase):
    def test_overlap_resolution_and_turn_merging(self):
        words = [
            {"text": "Hi", "start_ms": 100, "end_ms": 300, "confidence": 0.9},
            {"text": "there", "start_ms": 500, "end_ms": 800, "confidence": 1.0},
            {"text": ".", "start_ms": 800, "end_ms": 820, "confidence": 1.0},
            {"text": "Hey", "start_ms": 900, "end_ms": 1200, "confidence": 0.95},
        ]
        segments = [
            {"speaker": "SPK_A", "start_ms": 0, "end_ms": 920},
            {"speaker": "SPK_B", "start_ms": 880, "end_ms": 1300},
        ]
        rep = align_transcript(words, segments, max_pause_ms=400)
        self.assertEqual(len(rep.utterances), 2)
        self.assertEqual(rep.utterances[0]["speaker"], "SPK_A")
        self.assertEqual(rep.utterances[0]["text"], "Hi there.")
        self.assertEqual(rep.utterances[1]["speaker"], "SPK_B")
        self.assertEqual(rep.overlap_resolutions, 1)

    def test_micro_pause_splits_when_above_threshold(self):
        words = [
            {"text": "One", "start_ms": 100, "end_ms": 300},
            {"text": "Two", "start_ms": 1200, "end_ms": 1400},
        ]
        segments = [{"speaker": "SPK_A", "start_ms": 0, "end_ms": 2000}]
        rep = align_transcript(words, segments, max_pause_ms=500)
        self.assertEqual(len(rep.utterances), 2)
        self.assertEqual(rep.speaker_stats["SPK_A"]["utterance_count"], 2)

    def test_gap_tolerance_and_unknown_fallback(self):
        words = [
            {"text": "Near", "start_ms": 1050, "end_ms": 1200},
            {"text": "Far", "start_ms": 5000, "end_ms": 5200},
        ]
        segments = [{"speaker": "SPK_A", "start_ms": 0, "end_ms": 1000}]
        rep = align_transcript(words, segments, max_gap_ms=100)
        self.assertEqual(rep.utterances[0]["speaker"], "SPK_A")
        self.assertEqual(rep.utterances[1]["speaker"], "UNKNOWN")
        self.assertEqual(rep.unassigned_words, 1)

    def test_timestamp_formatting(self):
        self.assertEqual(format_timestamp_ms(65432), "01:05.432")

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(TranscriptAlignError):
            align_transcript([{"text": "bad", "start_ms": 500, "end_ms": 100}], [])
        with self.assertRaises(TranscriptAlignError):
            align_transcript([{"text": "ok", "start_ms": 0, "end_ms": 10, "confidence": 1.5}], [])
        with self.assertRaises(TranscriptAlignError):
            align_transcript([], [{"speaker": "", "start_ms": 0, "end_ms": 100}])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["total_words"], 7)
        self.assertEqual(len(data["utterances"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "asr.json"
            p.write_text(
                json.dumps(
                    {
                        "words": [{"text": "Hello", "start_ms": 10, "end_ms": 50}],
                        "segments": [{"speaker": "S1", "start_ms": 0, "end_ms": 100}],
                    }
                ),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["utterances"][0]["speaker"], "S1")
