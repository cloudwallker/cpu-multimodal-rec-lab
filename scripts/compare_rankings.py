"""Compare two saved rankings.json files from runs on the same dataset and split."""
import argparse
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


def compare(left_path, right_path, k, explain=0):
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
    for user, items in left.items():
        other = right[user]
        unchanged += items == other
        union = set(items).union(other)
        if union:
            overlaps.append(len(set(items).intersection(other)) / len(union))
            if explain and items != other:
                changed.append((overlaps[-1], user))
    result = {"k": k, "users": len(left), "identical_order": unchanged,
              "users_with_items": len(overlaps),
              "mean_jaccard": sum(overlaps) / len(overlaps) if overlaps else None}
    if explain:
        result["changes"] = [
            explain_changes(user, left[user], right[user], overlap)
            for overlap, user in heapq.nsmallest(explain, changed)
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--explain", type=int, default=0, metavar="N",
                        help="show up to N changed users, lowest overlap first")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.left, args.right, args.k, args.explain), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
