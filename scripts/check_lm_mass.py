"""Sum ARPA backoff probabilities over the entire vocabulary for train histories."""
from collections import Counter, defaultdict
from scripts.generalization import LM, ROOT, read
from pathlib import Path


def main():
    counts = Counter()
    for row in read(ROOT/"20h/train.json"):
        words = row["text"].split()
        counts.update(zip(words, words[1:]))
    histories = {h for h, _ in counts.most_common(100)}
    required = {h[1] for h in histories} | {"<s>"}
    direct = defaultdict(dict)
    weights = {}
    with Path(LM).with_suffix(".complete.arpa").open(encoding="utf8") as f:
        for order in (1, 2, 3):
            while next(f).strip() != f"\\{order}-grams:":
                pass
            for line in f:
                if not line.strip():
                    break
                cols = line.split()
                key = tuple(cols[1:order+1])
                if order == 1 or (order == 2 and key[0] in required) or key[:-1] in histories:
                    direct[key[:-1]][key[-1]] = 10**float(cols[0])
                if (order == 1 and key[0] in required) or key in histories:
                    weights[key] = 10**float(cols[-1])

    def prob(h, w):
        if w in direct[h]:
            return direct[h][w]
        return weights.get(h, 1.)*prob(h[1:], w) if h else 0.

    def mass(h):
        stored = sum(direct[h].values())
        if not h:
            return stored
        return stored + weights.get(h, 1.)*(mass(h[1:])-sum(prob(h[1:], w) for w in direct[h]))

    from functools import lru_cache
    mass = lru_cache(None)(mass)
    print("unigram, BOS", mass(()), mass(("<s>",)))
    for group in ([(w,) for w in required], histories):
        values = sorted(mass(h) for h in group)
        print(len(group), values[0], values[len(values)//2], values[-1],
              sum(abs(v-1) > .05 for v in values))
    for h, _ in counts.most_common(8):
        print(h, len(direct[h]), weights.get(h, 1.), mass(h))


if __name__ == "__main__":
    main()
