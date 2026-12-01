"""Strict two-annotator consensus counting for the demo stroll-eval round.

Rules follow the 2026-11-15 pipeline audit (issue A2):
- repeat (hidden quality-check) questions are excluded from consensus;
  the original question carries exactly one vote per annotator;
- X ("cannot judge") answers never contribute;
- a consensus label requires both annotators non-X with the same value.

The output is a frozen consensus file with quality statistics and the SHA-256
of every input, so the exam paper can be cited without re-deriving it.
"""
import sys as _sys, pathlib as _pl
_HERE=_pl.Path(__file__).resolve().parent
_REPO=_HERE.parents[1]
for _p in (str(_REPO/"experiments"/"annotation"), str(_REPO/"demo"/"engine"), str(_REPO/"demo"/"data_prep")):
    if _p not in _sys.path: _sys.path.insert(0,_p)


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json

from streetview_common import ROOT, write_json

DATASET = ROOT / "data/annotations/demo_stroll_eval_v1"
ANNOTATORS = ("001", "002")
CATEGORIES = ("A", "B", "C", "D", "E")
NAMES = {"A": "闲逛型", "B": "目的型", "C": "混合", "D": "服务型", "E": "非商业", "X": "看不出"}
# Two-pole usage for the recommendation benchmark: A = worth browsing,
# E = non-commercial; B/C/D are middle classes and stay unscored there.
POLES = {"A": "browse", "E": "non_commercial"}


def load_answers():
    ratings = json.loads((DATASET / "ratings.json").read_bytes())
    qmap = {q["question_id"]: q for q in ratings}
    answers, sources = {}, {}
    for annotator in ANNOTATORS:
        path = DATASET / "responses" / f"{annotator}.jsonl"
        sources[f"responses/{annotator}.jsonl"] = sha256(path.read_bytes()).hexdigest()
        votes = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["question_id"]
            # one vote per annotator per original question; later rows win
            if qid in qmap and "repeat_of" not in qmap[qid]:
                votes[qid] = row["value"]
        answers[annotator] = votes
    sources["ratings.json"] = sha256((DATASET / "ratings.json").read_bytes()).hexdigest()
    return ratings, qmap, answers, sources


def kappa_pabak(pairs):
    """Cohen's kappa and PABAK over non-X answer pairs (same category set)."""
    n = len(pairs)
    if not n:
        return None, None
    observed = sum(1 for a, b in pairs if a == b) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[c] / n * second[c] / n for c in CATEGORIES)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return kappa, 2 * observed - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DATASET / "stroll_consensus_v1.json"))
    args = parser.parse_args()

    ratings, qmap, answers, sources = load_answers()
    originals = [q for q in ratings if "repeat_of" not in q]

    # --- hidden-repeat self-consistency (quality check, not consensus input) ---
    repeat_answers = defaultdict(dict)
    for annotator in ANNOTATORS:
        path = DATASET / "responses" / f"{annotator}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "repeat_of" in qmap.get(row["question_id"], {}):
                repeat_answers[annotator][row["question_id"]] = row["value"]
    repeats = []
    for annotator in ANNOTATORS:
        agree = total = 0
        for q in ratings:
            if "repeat_of" in q:
                original = answers[annotator].get(q["repeat_of"])
                again = repeat_answers[annotator].get(q["question_id"])
                if original is not None and again is not None:
                    total += 1
                    agree += original == again
        repeats.append({"annotator": annotator, "agree": agree, "total": total,
                        "rate": round(agree / total, 3) if total else None})

    # --- pairwise agreement on original questions (non-X only) ---
    pairs, x_counts = [], Counter()
    blocks = []
    for q in originals:
        v1, v2 = answers["001"].get(q["question_id"]), answers["002"].get(q["question_id"])
        for annotator, v in zip(ANNOTATORS, (v1, v2)):
            if v == "X":
                x_counts[annotator] += 1
        consensus = None
        if v1 is not None and v2 is not None and v1 != "X" and v2 != "X":
            pairs.append((v1, v2))
            if v1 == v2:
                consensus = v1
        blocks.append({"question_id": q["question_id"], "area": q["area"],
                       "block": q["block"], "001": v1, "002": v2, "consensus": consensus})

    kappa, pabak = kappa_pabak(pairs)
    both_nonx = len(pairs)
    raw_agreement = sum(1 for a, b in pairs if a == b) / both_nonx if both_nonx else None

    # --- two-pole subset: both annotators used only A/E ---
    pole_pairs = [(a, b) for a, b in pairs if a in POLES and b in POLES]
    pole_agreement = (sum(1 for a, b in pole_pairs if a == b) / len(pole_pairs)
                     if pole_pairs else None)

    # --- consensus ledger ---
    per_area = {}
    consensus_rows = []
    for q, row in zip(originals, blocks):
        if row["consensus"]:
            consensus_rows.append(row)
            per_area.setdefault(row["area"], Counter())[row["consensus"]] += 1
    distribution = {area: {NAMES[k]: v for k, v in sorted(counter.items())}
                    for area, counter in per_area.items()}
    total_consensus = len(consensus_rows)
    positive = sum(1 for r in consensus_rows if r["consensus"] == "A")
    negative = sum(1 for r in consensus_rows if r["consensus"] == "E")
    middle = total_consensus - positive - negative

    payload = {
        "dataset": "demo_stroll_eval_v1",
        "rule": "strict consensus = both annotators non-X with the same value; "
                "repeats excluded, one vote per annotator per block",
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_sha256": sources,
        "n_questions": len(ratings),
        "n_originals": len(originals),
        "n_repeats": len(ratings) - len(originals),
        "repeat_self_consistency": repeats,
        "agreement": {
            "both_nonx_pairs": both_nonx,
            "raw_agreement": round(raw_agreement, 3) if raw_agreement else None,
            "cohens_kappa": round(kappa, 3) if kappa is not None else None,
            "pabak": round(pabak, 3) if pabak is not None else None,
            "x_answers": {a: x_counts[a] for a in ANNOTATORS},
            "two_pole_pairs": len(pole_pairs),
            "two_pole_agreement": round(pole_agreement, 3) if pole_agreement else None,
        },
        "consensus": {
            "total": total_consensus,
            "browse_pole_A": positive,
            "non_commercial_pole_E": negative,
            "middle_classes_BCD": middle,
            "per_area_distribution": distribution,
        },
        "blocks": blocks,
    }
    write_json(args.out, payload)
    print(f"consensus: {total_consensus}/{len(originals)} blocks "
          f"(A={positive}, E={negative}, B/C/D={middle})")
    print(f"agreement: kappa={kappa:.3f}, raw={raw_agreement:.0%}, "
          f"two-pole={pole_agreement:.0%} over {len(pole_pairs)} pairs"
          if pairs else "no pairs")
    for r in repeats:
        print(f"repeat self-consistency {r['annotator']}: {r['agree']}/{r['total']}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
