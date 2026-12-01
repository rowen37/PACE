"""Regression checks for original-question voting and profile statistics."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from streetview_evaluate import load_responses, consensus_ratings, rating_profiles, is_rating
from streetview_profile_levels import FIELDS, purity, excess_purity


def main():
    with TemporaryDirectory(prefix="pace_label_checks_") as tmp:
        root = Path(tmp)
        (root / "responses").mkdir()
        questions = [{"question_id": b, "kind": "rating", "area": "x", "block": b,
                      "field": "frontage", "options": [{"key": x} for x in ("A", "B", "X")]}
                     for b in "abcd"]
        questions.append(questions[0] | {"question_id": "repeat", "repeat_of": "a"})
        (root / "ratings.json").write_text(json.dumps(questions))
        by_id = {q["question_id"]: q for q in questions}
        for person, values in {"001": {"a": "A", "repeat": "A", "b": "A", "c": "X", "d": "A"},
                               "002": {"a": "B", "repeat": "A", "c": "A", "d": "A"}}.items():
            rows = [{k: q[k] for k in ("question_id", "kind", "area", "block", "field")} |
                    {"value": v, "annotator": person} for qid, v in values.items() for q in (by_id[qid],)]
            (root / "responses" / f"{person}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (root / "responses/003.jsonl").write_text("must not be read")
        responses = load_responses(root)
        assert responses["001"]["repeat"]["repeat_of"] == "a"
        assert consensus_ratings(responses) == {"frontage": {("x", "d"): "A"}}
        assert rating_profiles(responses, "002")[("x", "a")]["frontage"] == "B"
        assert not is_rating({"kind": "pairwise", "value": "b"})
        from feature_views_ablation import deduped_consensus as feature_labels
        from poi_density_ablation import deduped_consensus as density_labels
        from streetview_profile_audit import consensus_profiles
        assert feature_labels(root) == consensus_ratings(responses)
        assert density_labels(root)["frontage"] == {("x", "d"): "A"}
        assert consensus_profiles(root) == {("x", "d"): {"frontage": "A"}}
    profiles = {("x", b): dict(zip(FIELDS, "AAA" if b in "ab" else "BBB")) for b in "abcd"}
    groups = (("a", "b"), ("c", "d"))
    assert purity(groups, profiles, "x") == 1
    extended = {key: row | {"stroll": "A"} for key, row in profiles.items()}
    assert purity(groups, extended, "x") == purity(groups, profiles, "x")
    # Expected null purity is 2/3 for these size-two groups; sampled excess
    # must be positive, rather than the previous always-zero fallback.
    assert 0 < excess_purity(groups, extended, "x", random.Random(1))[1] < 1
    print("PASS: repeats, single votes, X, disagreement, two-person consensus, 003 exclusion, shared readers, extra fields and permutation baseline")


if __name__ == "__main__":
    main()
