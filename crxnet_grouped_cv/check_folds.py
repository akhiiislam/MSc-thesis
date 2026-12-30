"""Check that no duplicate group is split between folds: python check_folds.py"""
import csv
from collections import defaultdict
rows = list(csv.DictReader(open("data/dhash_groups_and_folds.csv", encoding="utf-8")))
for col in ("grouped_fold_seed42", "grouped_fold_seed43", "grouped_fold_seed44"):
    seen = defaultdict(set)
    for r in rows:
        seen[r["dhash_group"]].add(r[col])
    print(col, "| images", len(rows), "| groups", len(seen), "| groups split between folds:", sum(len(s) > 1 for s in seen.values()))
