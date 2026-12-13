"""Replay the frozen 50k decoder on the earlier seven-reader control."""
import hashlib
import json
from collections import defaultdict

from scripts.confirm_ruls_decoder import DATA, LM, OUT, clips
from asr.engines import create_engine, recognize_with_engine
from asr.g2p import normalize_text
from asr.metrics import cer, wer


def scores(rows):
    refs, old, new = zip(*rows)
    return dict(clips=len(rows), baseline_cer=cer(refs, old), baseline_wer=wer(refs, old),
                cer=cer(refs, new), wer=wer(refs, new))


def main():
    training = json.loads((DATA / "20h/train.json").read_text(encoding="utf8"))
    speakers = {row["speaker"] for row in training}
    hashes = {row["sha256"] for row in training}
    texts = {" ".join(normalize_text(row["text"])) for row in training}
    previous = (OUT / "fresh-test-w6_p-20.tsv").read_text(encoding="utf8").splitlines()
    recordings = []
    for line, clip in zip(previous, clips(), strict=True):
        reader, source, ref, old = line.split("\t")
        if (ref, reader, source) != clip[:3] or reader in speakers:
            raise ValueError(f"Unexpected control recording: {source}")
        if ref not in texts and hashlib.sha256(clip[3].tobytes()).hexdigest() not in hashes:
            recordings.append((*clip, old))
    if len(previous) != 175 or len({row[1] for row in recordings}) != 7:
        raise ValueError("Incomplete control")
    engine = create_engine("asr", "models/ru-gmm-20h-16-50000",
                           dict(histories=3, lm_scale=6, word_penalty=-10), lm_bin=LM)
    folder = DATA / "expanded-lexicons"
    by_reader = defaultdict(list)
    seconds = elapsed = 0
    with (folder / "control.tsv").open("w", encoding="utf8", buffering=1) as output:
        for ref, reader, source, audio, old in recordings:
            result = recognize_with_engine(engine, audio)
            seconds += result.audio_sec
            elapsed += result.proc_sec
            by_reader[reader].append((ref, old, result.text))
            print(reader, source, ref, old, result.text, sep="\t", file=output)
    report = dict(scores([row for group in by_reader.values() for row in group]),
                  excluded=len(previous)-len(recordings), rtf=elapsed/seconds,
                  readers={r: scores(group) for r, group in by_reader.items()})
    print(report)
    (folder / "control.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
