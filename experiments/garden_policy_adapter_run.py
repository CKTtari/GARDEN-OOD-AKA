"""Train small dataset schema adapters over a frozen shared query policy."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

from sentence_transformers import SentenceTransformer

from garden_dataset_adapters import LOADERS, load_extension_bundle
from garden_policy_validation_run import evaluate_dataset
from garden_protocol_validation_run import encode, shared_policy_checkpoint
from garden_query_policy import (
    AdaptedQueryToSupportPolicy,
    SchemaPolicyAdapter,
    build_policy_supervision_graph,
    derive_query_policy_supervision,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
DEFAULT_DATASETS = "hotpotqa,iirc,musique"


def run(args: argparse.Namespace) -> None:
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    unknown = sorted(set(names) - set(LOADERS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    base_checkpoint = shared_policy_checkpoint(args)
    if not base_checkpoint.exists():
        raise FileNotFoundError(f"Missing frozen shared policy: {base_checkpoint}")
    with base_checkpoint.open("rb") as handle:
        base_payload = pickle.load(handle)
    shared_policy = base_payload["policy"]
    model = SentenceTransformer(args.model, local_files_only=True)

    adapters = {}
    rows = []
    train_counts = {}
    for name in names:
        print(f"schema adapter {name}: loading bundle", flush=True)
        bundle = load_extension_bundle(name, seed=args.seed, memory_fraction=args.memory_fraction)
        train = sorted(bundle.metadata["split_indices"]["train"], key=lambda index: bundle.records[index].record_id)
        train_counts[name] = len(train)
        train_embeddings = encode(model, [bundle.records[index].query for index in train], args.batch_size)
        base_predictions = shared_policy.predict(train_embeddings)
        supervision_graph = build_policy_supervision_graph(bundle.edges)
        targets = [
            derive_query_policy_supervision(bundle.records[index], supervision_graph).policy
            for index in train
        ]
        adapter = SchemaPolicyAdapter(family_threshold=args.family_threshold).fit(base_predictions, targets)
        adapters[name] = adapter

        print(f"schema adapter {name}: validation base", flush=True)
        base_row = evaluate_dataset(bundle, model, shared_policy, args)
        base_row["policy"] = "shared"
        rows.append(base_row)
        print(f"schema adapter {name}: validation adapted", flush=True)
        adapted_row = evaluate_dataset(bundle, model, AdaptedQueryToSupportPolicy(shared_policy, adapter), args)
        adapted_row["policy"] = "shared-adapter"
        rows.append(adapted_row)

    dataset_tag = "-".join(names)
    tag = "-".join(part for part in (dataset_tag, args.output_tag) if part)
    output = OUT_DIR / f"garden_shared_policy_schema_adapter_diagnostics_{tag}_seed{args.seed}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["policy"] + [key for key in rows[0] if key != "policy"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    checkpoint = base_checkpoint.with_name(base_checkpoint.stem + "_schema-adapters.pkl")
    metadata = {
        "base_policy_checkpoint": str(base_checkpoint.relative_to(ROOT)),
        "datasets": names,
        "train_counts": train_counts,
        "model": args.model,
        "seed": args.seed,
        "memory_fraction": args.memory_fraction,
        "family_threshold": args.family_threshold,
        "validation_or_test_supervision": False,
        "adapter_inputs": "frozen_shared_policy_outputs_only",
        "diagnostics": str(output.relative_to(ROOT)),
    }
    with checkpoint.open("wb") as handle:
        pickle.dump({"shared_policy": shared_policy, "adapters": adapters, "metadata": metadata}, handle)
    output.with_suffix(".json").write_text(
        json.dumps({**metadata, "checkpoint": str(checkpoint.relative_to(ROOT))}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {output} rows={len(rows)}", flush=True)
    print(f"wrote {checkpoint}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--family-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--output-tag", default="")
    run(parser.parse_args())
