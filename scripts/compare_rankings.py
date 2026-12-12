"""Compare two saved rankings.json files from runs on the same dataset and split."""
import argparse
from collections import Counter
import heapq
import json
from pathlib import Path


def load_top_k(path, k):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError("expected a list of ranking records")
    rankings = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("expected a user and an item list")
        user, items = record.get("user"), record.get("items")
        if type(user) is not int or user < 0 or user in rankings:
            raise ValueError("user IDs must be unique nonnegative integers")
        if not isinstance(items, list) or any(type(x) is not int or x < 0 for x in items):
            raise ValueError("item IDs must be nonnegative integers")
        if len(set(items)) != len(items):
            raise ValueError("duplicate item in a ranking")
        rankings[user] = items[:k]
    return rankings


def explain_changes(user, before, after, overlap):
    old_ranks = {item: rank for rank, item in enumerate(before, 1)}
    new_items = set(after)
    return {
        "user": user,
        "jaccard": overlap,
        "added": [item for item in after if item not in old_ranks],
        "removed": [item for item in before if item not in new_items],
        "moved": [
            {"item": item, "from": old_ranks[item], "to": rank}
            for rank, item in enumerate(after, 1)
            if item in old_ranks and old_ranks[item] != rank
        ],
    }


def exposure_changes(left, right, limit):
    before = Counter(item for ranking in left.values() for item in ranking)
    after = Counter(item for ranking in right.values() for item in ranking)
    shifts = {item: after[item] - before[item] for item in before.keys() | after.keys()
              if after[item] != before[item]}
    largest = heapq.nsmallest(limit, shifts, key=lambda item: (-abs(shifts[item]), item))
    return {
        "distinct_before": len(before),
        "distinct_after": len(after),
        "new_items": len(after.keys() - before.keys()),
        "lost_items": len(before.keys() - after.keys()),
        "changed_items": len(shifts),
        "largest_changes": [
            {"item": item, "before": before[item], "after": after[item], "delta": shifts[item]}
            for item in largest
        ],
    }


def compare(left_path, right_path, k, explain=0, exposure=0, movement=False):
    if type(exposure) is not int or exposure < 0:
        raise ValueError("exposure must be a nonnegative integer")
    if type(explain) is not int or explain < 0:
        raise ValueError("explain must be a nonnegative integer")
    if type(k) is not int or k < 1:
        raise ValueError("k must be positive")
    left, right = load_top_k(left_path, k), load_top_k(right_path, k)
    if left.keys() != right.keys():
        raise ValueError("rankings contain different user cohorts")
    overlaps = []
    changed = []
    unchanged = 0
    reordered = replaced = 0
    for user, items in left.items():
        other = right[user]
        unchanged += items == other
        if not items and not other:
            continue
        if items == other:
            overlaps.append(1.0)
            continue
        # Validation guarantees that each ranking contains unique items.
        union_size = len(set(items).union(other))
        common = len(items) + len(other) - union_size
        if common == union_size:
            reordered += 1
        else:
            replaced += 1
        overlaps.append(common / union_size)
        if explain:
            changed.append((overlaps[-1], user))
    result = {"k": k, "users": len(left), "identical_order": unchanged,
              "users_with_items": len(overlaps),
              "mean_jaccard": sum(overlaps) / len(overlaps) if overlaps else None}
    if explain:
        result["changes"] = [
            explain_changes(user, left[user], right[user], overlap)
            for overlap, user in heapq.nsmallest(explain, changed)
        ]
    if movement:
        result["movement"] = {"reordered_only": reordered, "membership_changed": replaced}
    if exposure:
        result["exposure"] = exposure_changes(left, right, exposure)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--explain", type=int, default=0, metavar="N",
                        help="show up to N changed users, lowest overlap first")
    parser.add_argument("--exposure", type=int, default=0, metavar="N",
                        help="report item coverage and up to N largest changes in user reach")
    parser.add_argument("--movement", action="store_true",
                        help="separate reorderings from changes in membership")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.left, args.right, args.k, args.explain, args.exposure, args.movement), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
