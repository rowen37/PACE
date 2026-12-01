"""Generate the block-type (stroll mode) rating round over all imaged blocks."""

import argparse
from hashlib import sha256
import json
import random

from streetview_common import dataset_root, write_json

SEED = 20261116
FIELD = "stroll"
SPEC = {
    "question": "【街区类型】这片街区更适合哪种逛法？",
    "options": [
        {"key": "A", "label": "闲逛型：逛街看店为主，走路本身就是体验"},
        {"key": "B", "label": "目的型：一站一停，吃饭办事为主（如小吃街）"},
        {"key": "C", "label": "混合：既有可逛的店，也有目的地式的点"},
        {"key": "D", "label": "服务型：生活服务为主（超市、理发、药房等）"},
        {"key": "E", "label": "非商业街面"},
    ],
    "hint": "只依据照片判断主要业态形态与逛法；判断不了选「看不出」。",
}
UNSURE = {"key": "X", "label": "看不出 / 证据不足"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=dataset_root().__class__, default=dataset_root())
    parser.add_argument("--repeat-count", type=int, default=8)
    parser.add_argument("--only", help="generate questions for one area only")
    args = parser.parse_args()

    manifest = json.loads((args.dataset / "manifest.json").read_bytes())
    areas = [args.only] if args.only else list(manifest["blocks"])
    blocks = [(area, block) for area in areas for block in sorted(manifest["blocks"].get(area, {}))]
    path = args.dataset / "ratings.json"
    existing = json.loads(path.read_bytes())
    already = {q["area"] for q in existing if q.get("field") == FIELD}
    new_areas = [a for a in areas if a not in already]
    if not new_areas:
        raise SystemExit(f"stroll questions already exist for {areas}; nothing to add")
    blocks = [(a, b) for a, b in blocks if a in new_areas]
    next_id = max(int(q["question_id"][1:]) for q in existing) + 1

    rng = random.Random(SEED)
    questions = [{"question_id": f"r{next_id + i:04d}", "kind": "rating",
                  "area": area, "block": block, "field": FIELD,
                  "question": SPEC["question"], "options": SPEC["options"] + [UNSURE],
                  "hint": SPEC["hint"]}
                 for i, (area, block) in enumerate(blocks)]
    for j, q in enumerate(rng.sample(questions, min(args.repeat_count, len(questions)))):
        questions.append({**q, "question_id": f"r{next_id + len(questions) + j:04d}",
                          "repeat_of": q["question_id"]})
    rng.shuffle(questions)
    write_json(path, existing + questions)
    write_json(args.dataset / "stroll_protocol.json", {
        "seed": SEED, "field": FIELD, "spec": SPEC, "unsure": UNSURE,
        "areas": areas, "blocks": len(blocks), "repeat_count": args.repeat_count,
        "counts": {"added": len(questions), "total": len(existing) + len(questions)},
        "ratings_sha256": sha256(path.read_bytes()).hexdigest()})
    print(f"added {len(questions)} stroll questions over {len(blocks)} blocks "
          f"(areas: {new_areas})")


if __name__ == "__main__":
    main()
