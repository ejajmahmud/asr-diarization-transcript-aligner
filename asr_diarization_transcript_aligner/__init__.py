"""ASR Diarization Transcript Aligner for word-to-speaker attribution and turn merging."""
from .core import (
    AlignedUtterance,
    AlignmentReport,
    SpeakerSegment,
    TranscriptAlignError,
    WordToken,
    align_transcript,
    align_transcript_payload,
    format_timestamp_ms,
)

__version__ = "0.1.0"
__all__ = [
    "AlignedUtterance",
    "AlignmentReport",
    "SpeakerSegment",
    "TranscriptAlignError",
    "WordToken",
    "align_transcript",
    "align_transcript_payload",
    "format_timestamp_ms",
]
