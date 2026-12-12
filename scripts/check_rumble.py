"""Compare Silero onset times with and without the experimental rumble guard."""
import json
from pathlib import Path

from asr.audio import load_audio
from asr.cli import read_manifest
from asr.endpoint import Segmenter


def first_start(audio, guard):
    seg = Segmenter(silero_vad=True, vad_gain_db=6, rumble_guard=guard)
    for i in range(0, len(audio), seg.fl):
        events = seg.push(audio[i:i + seg.fl])
        if events:
            end = i + seg.fl
            return end * 1000 // seg.sr, (end - len(events[0][1])) * 1000 // seg.sr
    return None, None


def main():
    root = Path("data/ruls-pilot")
    entries = read_manifest(str(root / "validation.tsv"))
    rows = []
    for path, _ in entries:
        audio = load_audio(path, 16000)
        rows.append((Path(path).name, *first_start(audio, False), *first_start(audio, True)))
    delays = [b - a for _, a, _, b, _ in rows if a is not None and b is not None]
    summary = dict(clips=len(rows), missed_base=sum(r[1] is None for r in rows),
                   missed_guard=sum(r[3] is None for r in rows),
                   changed_audio_start=sum(r[2] != r[4] for r in rows),
                   delayed=sum(d > 0 for d in delays), over_128ms=sum(d > 128 for d in delays),
                   max_delay_ms=max(delays, default=None))
    print(summary)
    report = dict(summary=summary, columns=["file", "base_ms", "base_audio_ms",
                                           "guard_ms", "guard_audio_ms"], rows=rows)
    (root / "rumble-onsets.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
