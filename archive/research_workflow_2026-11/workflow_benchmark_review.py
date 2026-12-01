"""Read-only review of saved workflow results, splitting regions and decoders."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "workflow_benchmark"))
import inputs as I
import audit as benchmark_audit
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(source, output):
    output.mkdir(parents=True, exist_ok=False)
    paths = [source / name for name in ("profiles_P.csv", "profiles_P_200ep.csv",
                                      "representations_E.csv", "protocol.json", "report.md")]
    before = {str(p): digest(p) for p in paths}
    protocol = I.read(source / "protocol.json")
    mismatches = [name for name, expected in protocol["input_sha256"].items()
                  if digest(I.ROOT / name) != expected]
    p_rows = list(csv.DictReader((source / "profiles_P.csv").open()))
    grouped = defaultdict(list)
    for row in p_rows:
        grouped[row["area"], row["arm"], row["decoder"], row["epochs"]].append(row)
    summaries = []
    for (area, arm, decoder, epochs), rows in sorted(grouped.items()):
        gaps = [float(r["profile_gap_002"]) for r in rows if r["profile_gap_002"]]
        summaries.append({"area": area, "arm": arm, "decoder": decoder, "epochs": epochs,
            "runs": len(rows), "mean_gap": statistics.mean(gaps) if gaps else None,
            "observed_groups": [int(r["observed_groups"]) for r in rows],
            "largest_observed_shares": [float(r["largest_observed_group_share"]) for r in rows],
            "within_counts": [int(r["within_n"]) for r in rows],
            "cross_counts": [int(r["cross_n"]) for r in rows]})
    I.write_json(output / "profiles_by_decoder.json", summaries)
    _, consensus = I.profiles_all(source / "labels")
    methods = benchmark_audit.e_track_methods(source)
    observed = {a: I.observed_blocks(I.area_inputs(a)) for a in I.DEV_AREAS}
    e_rows = []
    for name, vectors_by_area in sorted(methods.items()):
        for area in I.DEV_AREAS:
            for field in I.E_FIELDS:
                truth = {key: value for key, value in consensus.get(field, {}).items()
                         if key[0] == area and key[1] in observed[area] and value != "X"}
                vectors = {(area, b): np.asarray(v) for b, v in vectors_by_area.get(area, {}).items()
                           if v is not None and np.linalg.norm(v) > 0}
                valid = all(key in vectors for key in truth)
                metrics = benchmark_audit.loo_1nn(vectors, truth) if valid else None
                e_rows.append({"area": area, "method": name, "field": field,
                    "status": "ok" if valid and metrics else "invalid_embedding_run",
                    "n_support": len(truth), **(metrics or {})})
    fields = ["area", "method", "field", "status", "n_support", "n", "accuracy",
              "balanced_accuracy", "majority_baseline"]
    with (output / "representations_by_area.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(e_rows)
    e_grouped = defaultdict(list)
    for row in e_rows:
        if row["status"] == "ok":
            e_grouped[row["area"], row["method"].split("|")[0], row["field"]].append(row)
    e_summary = [{"area": a, "method": m, "field": f, "runs": len(rows),
                  "n": rows[0]["n"], "accuracy": statistics.mean(r["accuracy"] for r in rows),
                  "balanced_accuracy": statistics.mean(r["balanced_accuracy"] for r in rows),
                  "majority_baseline": rows[0]["majority_baseline"]}
                 for (a, m, f), rows in sorted(e_grouped.items())]
    I.write_json(output / "representations_summary_by_area.json", e_summary)
    assert all(digest(Path(p)) == expected for p, expected in before.items())
    I.write_json(output / "review_provenance.json", {"source": str(source),
        "source_outputs_sha256": before, "frozen_input_hash_mismatches": mismatches,
        "note": "No training, no parameter or cut change; saved 50-epoch vectors scored within each area; original outputs unchanged"})
    print(f"{len(summaries)} P summaries split by decoder; {len(e_rows)} within-area E rows; input mismatches={mismatches}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.output)
