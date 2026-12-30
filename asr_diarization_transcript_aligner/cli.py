"""CLI entrypoint for asr-diarization-transcript-aligner."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import TranscriptAlignError, align_transcript_payload


def _demo_payload() -> Dict[str, Any]:
    return {
        "max_pause_ms": 500,
        "words": [
            {"text": "Welcome", "start_ms": 100, "end_ms": 450, "confidence": 0.99},
            {"text": "back", "start_ms": 500, "end_ms": 780, "confidence": 0.97},
            {"text": ",", "start_ms": 780, "end_ms": 800, "confidence": 0.99},
            {"text": "team.", "start_ms": 950, "end_ms": 1250, "confidence": 0.96},
            {"text": "Thanks", "start_ms": 1300, "end_ms": 1650, "confidence": 0.94},
            {"text": "for", "start_ms": 1700, "end_ms": 1900, "confidence": 0.95},
            {"text": "joining!", "start_ms": 1950, "end_ms": 2300, "confidence": 0.98},
        ],
        "segments": [
            {"speaker": "HOST", "start_ms": 0, "end_ms": 1350},
            {"speaker": "GUEST", "start_ms": 1280, "end_ms": 2400},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asr-diarization-transcript-aligner",
        description="Align ASR word timestamps with speaker diarization spans and merge turns.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in transcript alignment demo")
    parser.add_argument("--input", type=str, help="Path to JSON words/segments payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        report = align_transcript_payload(_demo_payload())
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.formatted_transcript)
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        report = align_transcript_payload(payload)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, TranscriptAlignError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.formatted_transcript)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
