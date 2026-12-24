"""The one run of the exploratory analyses of 보완 6 on T, the official test split.

    DDXKB_UNSEAL=1 uv run python -m ddxkb.run_posthoc --config-sha256 <digest> --workers N

It uses the configurations of the frozen protocol of 보완 3 and refuses to start unless DDXKB_UNSEAL=1 is set, no
file under paper1/ or the design documents is uncommitted, the protocol has the digest given on the command line,
and nothing under paper1/src differs from the commit of the validation runs of both analyses. The P1, P2-binary,
P2-value and B-BED runs must equal those of `run_eval` patient by patient before anything is written.

Outputs: bed_official.json and off_list.json under paper1/outputs/v3/posthoc/T, never over existing ones.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import yaml

from ddxkb.data import MANIFEST_DIR, REPO_ROOT, load_heldout, load_kb, read_manifest, unseal_requested
from ddxkb.evaluation import report, write_json
from ddxkb.experiment import BED_MAIN, Context, provenance, utc_now
from ddxkb.freeze import EVALUATION_SET, FROZEN_CONFIG, config_digest
from ddxkb.posthoc import OFF_LIST_MAIN, bed_official_suite, off_list_suite
from ddxkb.provenance import file_sha256
from ddxkb.run_dev import OUTPUT_DIR as DEV_DIR
from ddxkb.run_dev import check_reproduced
from ddxkb.run_eval import OUTPUT_DIR as EVAL_DIR
from ddxkb.run_eval import GateError, code_changes, policies, uncommitted
from ddxkb.runner import worker_pool

OUTPUT_DIR = "paper1/outputs/v3/posthoc"
VALIDATION_RUNS = ("bed_official.json", "off_list.json")


def check_gates(root: Path, expected_sha256: str) -> dict[str, object]:
    """The frozen protocol, once every condition of the module docstring holds; GateError otherwise."""
    if not unseal_requested():
        raise GateError("DDXKB_UNSEAL=1 is not set")
    changes = uncommitted(root)
    if changes:
        raise GateError(f"the work tree has uncommitted changes: {changes[:10]}")
    config = yaml.safe_load((root / FROZEN_CONFIG).read_text())
    if not config.get("config_sha256") == config_digest(config) == expected_sha256:
        raise GateError(f"{FROZEN_CONFIG} does not have the digest {expected_sha256}")
    for name in VALIDATION_RUNS:
        path = root / DEV_DIR / name
        if not path.exists():
            raise GateError(f"{path} does not exist; the analysis runs on validation first")
        record = json.loads(path.read_text())
        if record["limit"] is not None:
            raise GateError(f"{path} comes from a smoke run")
        changed = code_changes(root, record["provenance"]["commit"])
        if changed or record["provenance"]["paper1_changes"]:
            raise GateError(f"the code is not the one that wrote {path}: {changed[:10]}")
    manifest = read_manifest(EVALUATION_SET, root)
    if file_sha256(root / str(manifest["csv"])) != manifest["csv_sha256"]:
        raise GateError(f"{manifest['csv']} is not the file the {EVALUATION_SET} manifest was made from")
    return dict(config)


def run(config: dict[str, object], root: Path, out: Path, workers: int) -> None:
    target = out / EVALUATION_SET
    if target.exists():
        raise GateError(f"results exist at {target}")
    p1, p2, _ = policies(config)
    [value] = [cfg for cfg in p2 if cfg.name == "P2-value"]
    recorded = root / EVAL_DIR / EVALUATION_SET
    with worker_pool(workers) as pool:
        started_utc, started = utc_now(), time.perf_counter()
        ctx = Context(root, load_kb(root), load_heldout(EVALUATION_SET, root), EVALUATION_SET, target, pool, workers)
        for relative in ("data/ddxplus/20043374.zip", str(read_manifest(EVALUATION_SET, root)["csv"])):
            ctx.record_input(relative)
        ctx.record_input(f"{MANIFEST_DIR}/{EVALUATION_SET}.json")
        bed_entries, bed = bed_official_suite(ctx, value)
        off_entries, clean = off_list_suite(ctx, p1, p2)
        reproduces = {
            "B-BED": check_reproduced(
                ctx, None, "B-BED", bed, bed_entries["B-BED"], "baselines.json", "B-BED", BED_MAIN, records=recorded
            ),
            **{
                name: check_reproduced(
                    ctx, None, name, clean[name], report(clean[name]), "main.json", name, records=recorded
                )
                for name in OFF_LIST_MAIN
            },
        }
        meta = {
            **provenance(ctx, f"posthoc {EVALUATION_SET}", started_utc, started, 0),
            "protocol_sha256": config["config_sha256"],
        }
    for name, entries in (("bed_official", bed_entries), ("off_list", off_entries)):
        write_json(target / f"{name}.json", {**entries, "reproduces": reproduces, "provenance": meta})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ddxkb.run_posthoc", description="The exploratory analyses on T.")
    ap.add_argument("--config-sha256", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = args.root.resolve()
    try:
        run(check_gates(root, args.config_sha256), root, root / OUTPUT_DIR, args.workers)
    except GateError as e:
        raise SystemExit(f"run_posthoc refused: {e}") from e


if __name__ == "__main__":
    main()
