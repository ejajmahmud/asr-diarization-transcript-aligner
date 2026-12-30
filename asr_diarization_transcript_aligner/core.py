"""Temporal alignment of ASR word tokens with speaker diarization spans."""
from dataclasses import asdict, dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence


ATTACH_LEFT_PUNCT: FrozenSet[str] = frozenset({".", ",", "!", "?", ";", ":", ")", "]", "%"})


class TranscriptAlignError(ValueError):
    """Raised when ASR word tokens or diarization segments have invalid timestamps."""


@dataclass(frozen=True)
class WordToken:
    """Single word-level ASR output with millisecond timestamps."""

    text: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.text or not str(self.text).strip():
            raise TranscriptAlignError("WordToken text must be non-empty.")
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise TranscriptAlignError(f"Invalid WordToken range: [{self.start_ms}, {self.end_ms}].")
        if not (0.0 <= self.confidence <= 1.0):
            raise TranscriptAlignError("WordToken confidence must be in [0.0, 1.0].")


@dataclass(frozen=True)
class SpeakerSegment:
    """Speaker diarization interval in milliseconds."""

    speaker: str
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if not self.speaker or not str(self.speaker).strip():
            raise TranscriptAlignError("SpeakerSegment speaker must be non-empty.")
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise TranscriptAlignError(f"Invalid SpeakerSegment range: [{self.start_ms}, {self.end_ms}].")


@dataclass(frozen=True)
class AlignedUtterance:
    """Merged speaker-attributed transcript block."""

    speaker: str
    start_ms: int
    end_ms: int
    text: str
    word_count: int
    avg_confidence: float
    overlap_resolved: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AlignmentReport:
    """Full alignment result with speaker statistics and formatted transcript."""

    total_words: int
    unassigned_words: int
    overlap_resolutions: int
    utterances: List[Dict[str, Any]]
    speaker_stats: Dict[str, Dict[str, Any]]
    formatted_transcript: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds as MM:SS.mmm."""
    total_sec, rem_ms = divmod(max(0, ms), 1000)
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


def _join_tokens(tokens: List[str]) -> str:
    out: List[str] = []
    for tok in tokens:
        t = tok.strip()
        if not out:
            out.append(t)
        elif t in ATTACH_LEFT_PUNCT or t.startswith("'"):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out)


def _coerce_words(words: Sequence[Any]) -> List[WordToken]:
    out: List[WordToken] = []
    for w in words:
        if isinstance(w, WordToken):
            out.append(w)
        elif isinstance(w, dict):
            out.append(
                WordToken(
                    text=str(w["text"]),
                    start_ms=int(w["start_ms"]),
                    end_ms=int(w["end_ms"]),
                    confidence=float(w.get("confidence", 1.0)),
                )
            )
        else:
            raise TranscriptAlignError("Each word must be WordToken or dict.")
    return sorted(out, key=lambda x: (x.start_ms, x.end_ms))


def _coerce_segments(segments: Sequence[Any]) -> List[SpeakerSegment]:
    out: List[SpeakerSegment] = []
    for s in segments:
        if isinstance(s, SpeakerSegment):
            out.append(s)
        elif isinstance(s, dict):
            out.append(
                SpeakerSegment(
                    speaker=str(s["speaker"]),
                    start_ms=int(s["start_ms"]),
                    end_ms=int(s["end_ms"]),
                )
            )
        else:
            raise TranscriptAlignError("Each segment must be SpeakerSegment or dict.")
    return sorted(out, key=lambda x: (x.start_ms, x.end_ms))


def align_transcript(
    words: Sequence[Any],
    segments: Sequence[Any],
    max_pause_ms: int = 600,
    max_gap_ms: int = 250,
    unknown_speaker: str = "UNKNOWN",
) -> AlignmentReport:
    """Align ASR word tokens with speaker diarization segments and merge intra-speaker turns."""
    if max_pause_ms < 0 or max_gap_ms < 0:
        raise TranscriptAlignError("max_pause_ms and max_gap_ms must be non-negative.")

    word_list = _coerce_words(words)
    seg_list = _coerce_segments(segments)

    assigned: List[Dict[str, Any]] = []
    prev_speaker: Optional[str] = None
    unassigned_count = 0
    overlap_resolutions = 0

    for w in word_list:
        overlaps: List[tuple] = []
        w_mid = (w.start_ms + w.end_ms) / 2.0
        for seg in seg_list:
            ov = min(w.end_ms, seg.end_ms) - max(w.start_ms, seg.start_ms)
            if ov > 0 or (w.start_ms == w.end_ms and seg.start_ms <= w.start_ms <= seg.end_ms):
                seg_mid = (seg.start_ms + seg.end_ms) / 2.0
                overlaps.append((ov, -abs(w_mid - seg_mid), 1 if seg.speaker == prev_speaker else 0, seg.speaker))

        overlap_flag = len({item[3] for item in overlaps}) > 1
        if overlap_flag:
            overlap_resolutions += 1

        if overlaps:
            overlaps.sort(reverse=True)
            chosen_speaker = overlaps[0][3]
        else:
            best_gap: Optional[int] = None
            chosen_speaker = unknown_speaker
            for seg in seg_list:
                gap = max(0, seg.start_ms - w.end_ms, w.start_ms - seg.end_ms)
                if gap <= max_gap_ms and (best_gap is None or gap < best_gap):
                    best_gap = gap
                    chosen_speaker = seg.speaker
            if chosen_speaker == unknown_speaker:
                unassigned_count += 1

        prev_speaker = chosen_speaker
        assigned.append({"word": w, "speaker": chosen_speaker, "overlap_resolved": overlap_flag})

    utterances: List[AlignedUtterance] = []
    if assigned:
        grp_speaker = assigned[0]["speaker"]
        grp_words = [assigned[0]["word"]]
        grp_overlap = assigned[0]["overlap_resolved"]

        for item in assigned[1:]:
            w = item["word"]
            spk = item["speaker"]
            gap = w.start_ms - grp_words[-1].end_ms
            if spk == grp_speaker and gap <= max_pause_ms:
                grp_words.append(w)
                grp_overlap = grp_overlap or item["overlap_resolved"]
            else:
                utterances.append(
                    AlignedUtterance(
                        speaker=grp_speaker,
                        start_ms=grp_words[0].start_ms,
                        end_ms=grp_words[-1].end_ms,
                        text=_join_tokens([gw.text for gw in grp_words]),
                        word_count=len(grp_words),
                        avg_confidence=round(sum(gw.confidence for gw in grp_words) / len(grp_words), 4),
                        overlap_resolved=grp_overlap,
                    )
                )
                grp_speaker = spk
                grp_words = [w]
                grp_overlap = item["overlap_resolved"]

        utterances.append(
            AlignedUtterance(
                speaker=grp_speaker,
                start_ms=grp_words[0].start_ms,
                end_ms=grp_words[-1].end_ms,
                text=_join_tokens([gw.text for gw in grp_words]),
                word_count=len(grp_words),
                avg_confidence=round(sum(gw.confidence for gw in grp_words) / len(grp_words), 4),
                overlap_resolved=grp_overlap,
            )
        )

    speaker_stats: Dict[str, Dict[str, Any]] = {}
    for utt in utterances:
        entry = speaker_stats.setdefault(utt.speaker, {"word_count": 0, "utterance_count": 0, "speaking_ms": 0})
        entry["word_count"] += utt.word_count
        entry["utterance_count"] += 1
        entry["speaking_ms"] += max(0, utt.end_ms - utt.start_ms)

    formatted = "\n".join(
        f"[{format_timestamp_ms(u.start_ms)} - {format_timestamp_ms(u.end_ms)}] {u.speaker}: {u.text}"
        for u in utterances
    )

    return AlignmentReport(
        total_words=len(word_list),
        unassigned_words=unassigned_count,
        overlap_resolutions=overlap_resolutions,
        utterances=[u.to_dict() for u in utterances],
        speaker_stats=speaker_stats,
        formatted_transcript=formatted,
    )


def align_transcript_payload(payload: Dict[str, Any]) -> AlignmentReport:
    """Align a JSON payload containing words, segments, and optional pause/gap settings."""
    if not isinstance(payload, dict):
        raise TranscriptAlignError("Payload must be a JSON object.")
    return align_transcript(
        words=payload.get("words", []),
        segments=payload.get("segments", []),
        max_pause_ms=int(payload.get("max_pause_ms", 600)),
        max_gap_ms=int(payload.get("max_gap_ms", 250)),
        unknown_speaker=str(payload.get("unknown_speaker", "UNKNOWN")),
    )
