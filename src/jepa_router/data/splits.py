"""Strict group-aware and temporal dataset splitting with leakage verification."""

from __future__ import annotations

from typing import Literal

import numpy as np

from jepa_router.data.schemas import DatasetSplits, RoutingDataset, SplitManifest


def _time_range(ds: RoutingDataset) -> tuple[float, float] | None:
    if not ds.records:
        return None
    ts = [r.timestamp for r in ds.records]
    return (float(min(ts)), float(max(ts)))


def assert_no_leakage(
    splits: dict[str, RoutingDataset],
    *,
    require_temporal_order: bool = False,
    temporal_order: tuple[str, ...] = ("pretrain", "train_sup", "val", "cal", "test"),
) -> None:
    """Raise ValueError if any split_group or query_id overlaps across splits."""
    seen_groups: dict[str, str] = {}
    for name, ds in splits.items():
        for g in ds.unique_groups():
            if g in seen_groups:
                raise ValueError(
                    f"Data leakage detected: split_group {g!r} appears in both "
                    f"{seen_groups[g]!r} and {name!r}."
                )
            seen_groups[g] = name

    if require_temporal_order:
        prev_max: float | None = None
        prev_name: str | None = None
        for name in temporal_order:
            ds = splits.get(name)
            if ds is None or len(ds) == 0:
                continue
            tr = _time_range(ds)
            assert tr is not None
            if prev_max is not None and tr[0] < prev_max:
                raise ValueError(
                    f"Temporal leakage detected: {name!r} min timestamp {tr[0]} < "
                    f"{prev_name!r} max timestamp {prev_max}."
                )
            prev_max = tr[1]
            prev_name = name


def _normalize_fractions(fractions: dict[str, float]) -> dict[str, float]:
    total = sum(fractions.values())
    if total <= 0:
        raise ValueError("Split fractions must sum to a positive value.")
    return {k: v / total for k, v in fractions.items()}


def create_splits(
    dataset: RoutingDataset,
    *,
    strategy: Literal["group", "temporal", "hybrid"] = "group",
    fractions: dict[str, float] | None = None,
    seed: int = 0,
) -> DatasetSplits:
    """Partition a RoutingDataset into disjoint pretrain/train_sup/val/cal/test splits."""
    fracs = _normalize_fractions(
        fractions
        or {
            "pretrain": 0.45,
            "train_sup": 0.20,
            "val": 0.10,
            "cal": 0.10,
            "test": 0.15,
        }
    )
    split_order = ["pretrain", "train_sup", "val", "cal", "test"]
    for key in split_order:
        if key not in fracs:
            raise ValueError(f"Missing required split key {key!r}.")

    # Map each split_group to all its record indices and its earliest/latest timestamps.
    group_to_indices: dict[str, list[int]] = {}
    group_min_ts: dict[str, float] = {}
    for idx, rec in enumerate(dataset.records):
        grp = rec.split_group or rec.query_id
        group_to_indices.setdefault(grp, []).append(idx)
        if grp not in group_min_ts or rec.timestamp < group_min_ts[grp]:
            group_min_ts[grp] = rec.timestamp

    groups = list(group_to_indices.keys())
    if len(groups) < len(split_order):
        raise ValueError(f"Need at least {len(split_order)} distinct split_groups, got {len(groups)}.")

    rng = np.random.default_rng(seed)
    if strategy == "group":
        rng.shuffle(groups)
    elif strategy == "temporal":
        groups.sort(key=lambda g: (group_min_ts[g], g))
    elif strategy == "hybrid":
        # Temporal boundary separates historical (pretrain+train_sup) from future (val+cal+test);
        # within historical/future buckets, shuffle groups.
        groups.sort(key=lambda g: (group_min_ts[g], g))
        hist_frac = fracs["pretrain"] + fracs["train_sup"]
        cut = max(2, min(len(groups) - 3, int(round(hist_frac * len(groups)))))
        hist_groups = groups[:cut]
        fut_groups = groups[cut:]
        rng.shuffle(hist_groups)
        rng.shuffle(fut_groups)
        groups = hist_groups + fut_groups
    else:
        raise ValueError(f"Unknown split strategy {strategy!r}.")

    # Allocate at least 1 group per split, remaining proportionally.
    n_groups = len(groups)
    counts = {k: 1 for k in split_order}
    rem = n_groups - len(split_order)
    raw_extra = [fracs[k] * rem for k in split_order]
    floors = [int(np.floor(x)) for x in raw_extra]
    for k, fl in zip(split_order, floors):
        counts[k] += fl
    leftover = rem - sum(floors)
    remainders = np.argsort([-(x - fl) for x, fl in zip(raw_extra, floors)])
    for idx in remainders[:leftover]:
        counts[split_order[idx]] += 1

    split_datasets: dict[str, RoutingDataset] = {}
    cursor = 0
    for k in split_order:
        chosen_groups = groups[cursor : cursor + counts[k]]
        cursor += counts[k]
        rec_indices = [i for g in chosen_groups for i in group_to_indices[g]]
        split_datasets[k] = dataset.subset(rec_indices, split_name=k)

    # In temporal mode, verify strict non-decreasing group timestamps across splits.
    assert_no_leakage(
        split_datasets,
        require_temporal_order=(strategy == "temporal"),
        temporal_order=tuple(split_order),
    )

    manifest = SplitManifest(
        strategy=strategy,
        fingerprints={k: ds.fingerprint for k, ds in split_datasets.items()},
        record_counts={k: len(ds) for k, ds in split_datasets.items()},
        group_counts={k: len(ds.unique_groups()) for k, ds in split_datasets.items()},
        time_ranges={k: _time_range(ds) for k, ds in split_datasets.items()},
    )
    return DatasetSplits(
        pretrain=split_datasets["pretrain"],
        train_sup=split_datasets["train_sup"],
        val=split_datasets["val"],
        cal=split_datasets["cal"],
        test=split_datasets["test"],
        manifest=manifest,
    )
