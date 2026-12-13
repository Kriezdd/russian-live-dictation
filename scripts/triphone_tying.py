"""Compare train-only state tying schemes on the aligned triphone inventory."""
from collections import Counter, defaultdict
import csv
import json

from scripts.triphone_inventory import DATA, MODEL, OUT, Lexicon, contexts, normalize_text, phones


def build(inventory, readers, threshold, side):
    exact = {k for k, (frames, _) in inventory.items()
             if min(frames) >= threshold and len(readers[k]) >= 3}
    groups = defaultdict(list)
    if side != "mono":
        for key in inventory.keys() - exact:
            left, center, right = key
            group = (left, center, "*") if side == "left" else ("*", center, right)
            groups[group].append(key)
    tied = set()
    for group, members in groups.items():
        totals = map(sum, zip(*(inventory[k][0] for k in members)))
        speakers = set().union(*(readers[k] for k in members))
        if min(totals) >= threshold and len(speakers) >= 3:
            tied.add(group)
    return exact, tied


def resolve(key, exact, tied):
    left, center, right = key
    for label, group in [("exact", key), ("left", (left, center, "*")),
                         ("right", ("*", center, right))]:
        if group in (exact if label == "exact" else tied):
            return label, group
    return "mono", ("*", center, "*")


def main():
    inventory = {}
    readers = defaultdict(set)
    counts = Counter()
    with (OUT / "inventory.tsv").open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = tuple(row[field] for field in ("left", "center", "right"))
            inventory[key] = ([int(row[f"s{i}"]) for i in range(3)], int(row["count"]))
    for row in json.loads((DATA / "train.json").read_text(encoding="utf8")):
        for word in normalize_text(row["text"]):
            for key in contexts(phones(word)):
                readers[key].add(row["speaker"])
                counts[key] += 1
    if counts != Counter({k: n for k, (_, n) in inventory.items()}):
        raise ValueError("Train counts differ from aligned inventory")
    lex = Lexicon.load(MODEL / "lexicon.txt")
    vocab = {k for variants in lex.prons.values() for seq in variants for k in contexts(seq)}
    report = []
    for threshold in (500, 1000):
        for side in ("mono", "left", "right"):
            exact, tied = build(inventory, readers, threshold, side)
            occurrences = Counter()
            for k, n in counts.items():
                occurrences[resolve(k, exact, tied)[0]] += n
            unseen = Counter(resolve(k, exact, tied)[0] for k in vocab - counts.keys())
            report.append(dict(min_frames=threshold, side=side, exact=len(exact),
                               pools=len(tied), occurrences=dict(sorted(occurrences.items())),
                               unseen_lexicon=dict(sorted(unseen.items()))))
    exact, tied = build(inventory, readers, 500, "left")
    mapping = {"version": 1, "boundary": "#", "silence": "shared",
               "state_order": [0, 1, 2], "backoff": ["exact", "left", "mono"],
               "exact": sorted(exact), "left": sorted(tied)}
    path = OUT / "tying-map.json"
    path.write_text(json.dumps(mapping, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf8")
    saved = json.loads(path.read_text(encoding="utf8"))
    restored = [set(map(tuple, saved[name])) for name in ("exact", "left")]
    for key in vocab | inventory.keys():
        if resolve(key, *restored) != resolve(key, exact, tied):
            raise ValueError(f"Mapping round trip failed for {key}")
    (OUT / "tying.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
