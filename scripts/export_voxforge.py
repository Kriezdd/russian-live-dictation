"""Read little-endian PocketSphinx 16-bit quantized trigram tries.

Layout: cmusphinx/pocketsphinx src/lm/lm_trie.c and lm_trie_quant.c.
Validate trie ranges, vocabulary, explicit probabilities and ARPA counts.
"""
import math
import struct
from pathlib import Path

import numpy as np

from asr.lm import PocketSphinxLM

SOURCE = Path("models/voxforge-ru/voxforge_ru.lm.bin")


def export(source=SOURCE):
    dest = source.with_suffix(".complete.arpa")
    data = source.read_bytes()
    if data[:20] != b"Trie Language Model\x03":
        raise ValueError("Expected a PocketSphinx trigram trie")
    u, b, t = struct.unpack_from("<III", data, 20)
    q = np.frombuffer(data, "<f4", 3*65536, 36).reshape(3, -1)
    offset = 36 + q.nbytes
    uni = np.frombuffer(data, "<f4,<f4,<u4", u+1, offset)
    offset += uni.nbytes
    w, p = u.bit_length(), t.bit_length()
    big = w + 32 + p
    tri = w + 16
    mid = offset + ((b+1)*big+7)//8 + 8
    end = mid + ((t+1)*tri+7)//8 + 8
    if struct.unpack_from("<I", data, end)[0] != len(data)-end-4:
        raise ValueError("Bad vocabulary length")
    words = data[end+4:].decode("utf8").split("\0")
    if len(words) != u+1 or words.pop() or len(set(words)) != u or any(
            not s or len(s.split()) != 1 or s.strip() != s for s in words):
        raise ValueError("Invalid vocabulary")

    def field(start, width, count, skip, bits):
        pos = np.arange(count, dtype=np.uint64)*width + skip
        view = np.ndarray((len(data)-start-7,), "<u8", data, start, strides=(1,))
        return ((view[pos//8] >> (pos % 8)) & ((1 << bits)-1)).astype(np.int64)

    prev = field(offset, big, b, 0, w)
    older = field(mid, tri, t, 0, w)
    starts = uni["f2"].astype(np.int64)
    links = field(offset, big, b+1, w+32, p)
    # VoxForge reserves 445 unused bigram slots. The last reachable
    # pointer must still cover all trigrams, with only zero padding after it.
    used = int(starts[-1])
    if used < b:
        if (links[used] != t or links[used+1:].any() or prev[used:].any()
                or field(offset, big, b, w, 32)[used:].any()):
            raise ValueError("Nonempty unreachable bigrams")
        print("Unused bigram slots", b-used)
        b, prev, links = used, prev[:used], links[:used+1]
    for ranges, count, ids in ((starts, b, prev), (links, t, older)):
        if ranges[0] or ranges[-1] != count or np.any(np.diff(ranges)<0) or ids.max() >= u:
            raise ValueError((ranges[:3], ranges[-3:], count, ids.max()))
        bad = np.flatnonzero(np.diff(ids) <= 0)+1
        if ids is prev and len(np.setdiff1d(bad, ranges)):
            raise ValueError("Unsorted children")
    next_word = np.repeat(np.arange(u), np.diff(starts))
    parents = np.repeat(np.arange(b), np.diff(links))
    # Canonical repair: sort within each history and retain the highest
    # stored probability for a duplicate. Never modify the binary model.
    probs3 = q[2, field(mid, tri, t, w, 16)]
    broken = np.unique(parents[np.setdiff1d(bad, links)])
    keep = np.ones(t, bool)
    for j in broken:
        lo, hi = links[j:j+2]
        order = np.lexsort((-probs3[lo:hi], older[lo:hi]))
        older[lo:hi] = older[lo:hi][order]
        probs3[lo:hi] = probs3[lo:hi][order]
        keep[lo+1:hi] = np.diff(older[lo:hi]) != 0
    older, parents, probs3 = older[keep], parents[keep], probs3[keep]
    print("Reordered ranges, duplicate triples", len(broken), t-len(parents))
    t = len(parents)
    repaired = np.isin(parents, broken)
    lm = PocketSphinxLM(str(source))
    scale = lm.logmath.log_to_ln(1000000)/1000000/math.log(10)
    tmp = dest.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="\n") as out:
        out.write(f"\\data\\\nngram 1={u}\nngram 2={b}\nngram 3={t}\n")
        for order, ids, probs, backoff in (
            (1, [np.arange(u)], uni["f0"][:-1], uni["f1"][:-1]),
            (2, [prev, next_word], q[0, field(offset, big, b, w+16, 16)],
             q[1, field(offset, big, b, w, 16)]),
            (3, [older, prev[parents], next_word[parents]], probs3, None)
        ):
            out.write(f"\n\\{order}-grams:\n")
            for i, (indices, prob) in enumerate(zip(zip(*ids, strict=True), probs, strict=True)):
                tokens = [words[j] for j in indices]
                value = float(prob)*scale
                if i % 997 == 0 and not (order == 3 and repaired[i]):
                    actual = lm.logmath.log_to_ln(lm.model.prob(tokens[::-1])) / math.log(10)
                    if abs(actual-value) > 0.0001:
                        raise ValueError((tokens, actual, value))
                suffix = "" if backoff is None else f"\t{float(backoff[i])*scale:.7f}"
                out.write(f"{value:.7f}\t" + "\t".join(tokens) + suffix + "\n")
            print(order, len(probs), flush=True)
        out.write("\n\\end\\\n")
    with tmp.open(encoding="utf8") as f:
        for order, count in enumerate((u, b, t), 1):
            while (line := next(f)).strip() != f"\\{order}-grams:":
                pass
            for _ in range(count):
                parts = next(f).split()
                if len(parts) != order+1+(order < 3) or not math.isfinite(float(parts[0])):
                    raise ValueError("Invalid ARPA row")
        if f.read().strip() != "\\end\\":
            raise ValueError("Invalid ARPA footer")
    tmp.replace(dest)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    export()
