"""Physical category and length quotas for the shared mini evaluation mix."""

from teutonic.evaluation.categories import apportion
from teutonic.evaluation.packed_text import validate_mix


def shared_targets(mix, parent, budget):
    validate_mix(parent)
    # Older immutable manifest pins used mechanism_ids.
    channel_ids = mix.get("channel_ids", mix.get("mechanism_ids"))
    if (
        mix["format"] != "teutonic-mini-shared-mix-v1"
        or channel_ids != [1, 2, 3, 4]
        or ("mechanism_ids" in mix and mix["mechanism_ids"] != channel_ids)
        or parent["competition"] != "main4"
        or any(
            mix[k] != parent[k]
            for k in ("dataset", "sampling", "token_budget", "empty_bucket_policy")
        )
        or mix["empty_bucket_policy"] != "discard-under-1m-v1"
    ):
        raise ValueError("mini definition and MAIN4 parent disagree")
    groups, buckets = mix["groups"], mix["length_buckets"]
    if [(b["label"], b["min"], b["max"], b["quota_basis_points"]) for b in buckets] != [
        ("2-4096", 2, 4096, 5000),
        ("4097-16384", 4097, 16384, 5000),
    ]:
        raise ValueError("unexpected short/long split")
    weights = [g["quota_basis_points"] for g in groups]
    datasets = [s for group in groups for s in group["dataset_quota_basis_points"]]
    if (
        any(type(w) is not int or w <= 0 for w in weights)
        or sum(weights) != 10000
        or len(set(datasets)) != len(datasets)
        or len({g["name"] for g in groups}) != len(groups)
    ):
        raise ValueError("invalid group quotas or duplicate source")
    targets = {}
    for group, target in zip(
        groups, apportion(budget, len(groups), weights), strict=True
    ):
        sources = group["dataset_quota_basis_points"]
        if (
            not sources
            or any(type(w) is not int or w <= 0 for w in sources.values())
            or sum(sources.values()) != 10000
        ):
            raise ValueError("dataset token quotas must sum to 10000 basis points")
        for bucket, budget in zip(
            buckets,
            apportion(target, len(buckets), [b["quota_basis_points"] for b in buckets]),
            strict=True,
        ):
            for source, nominal in zip(
                sources, apportion(budget, len(sources), list(sources.values())), strict=True
            ):
                rows = sorted(
                    (r for r in parent["categories"] if r["dataset"] == source),
                    key=lambda r: r["category"],
                )
                if not rows:
                    raise ValueError(f"{source} missing from MAIN4")
                for row, tokens in zip(
                    rows, apportion(nominal, len(rows), [r["weight"] for r in rows]), strict=True
                ):
                    key = (source, row["category"])
                    if key not in targets:
                        targets[key] = (row, [])
                    targets[key][1].append(tokens)
    return list(targets.values())
