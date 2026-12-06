"""Shared command-line arguments and error handling for scripts/*.py."""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Callable

from wvbench import settings
from wvbench.resolve import Resolved, resolve
from wvbench.settings import ConfigError

INDEX_CHOICES = ("flat", "hnsw")
# populate --ingest value -> ingest.mode in profiles.toml
INGEST_MODES = {"client": "client_fixed", "dynamic": "client_dynamic", "server": "server_side"}


def parser(description: str, dataset_required: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", nargs=None if dataset_required else "?", default=settings.default_dataset(),
                   help="dataset name, e.g. cohere-small-100k (default: $WVB_DATASET)")
    p.add_argument("--index", choices=INDEX_CHOICES, default=settings.default_index(),
                   help="flat = no index, exact search (Common Baseline, default); hnsw = extra experiment "
                        "(default: $INDEX or flat)")
    p.add_argument("--profile", help="HNSW profile instead of the automatic choice (implies --index hnsw)")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting, e.g. max_connections=32 or ingest.batch_size=2000 (repeatable)")
    p.add_argument("--allow-oversize", action="store_true",
                   help="run even if the memory estimate exceeds the budget")
    return p


def add_ingest(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ingest", choices=tuple(INGEST_MODES), default=settings.default_ingest(),
                   help="how batches are sent: client = fixed client-side batches (default), "
                        "dynamic = client-side with adaptive size, server = Weaviate server-side batching "
                        "(the server tells the client how much to send) (default: $INGEST_MODE or client)")
    p.add_argument("--stream-concurrency", type=int, metavar="N",
                   help="--ingest server: number of parallel streams (default from profiles.toml)")


def parse(p: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    # Allow `script.py --param x=1 glove` as well as `script.py glove --param x=1`.
    args = p.parse_intermixed_args(argv)
    if not args.dataset:
        p.error("dataset is required (argument or $WVB_DATASET)")
    if args.index not in INDEX_CHOICES:
        p.error(f"--index must be one of {INDEX_CHOICES} (check $INDEX)")
    if getattr(args, "ingest", None) is not None and args.ingest not in INGEST_MODES:
        p.error(f"--ingest must be one of {tuple(INGEST_MODES)} (check $INGEST_MODE)")
    return args


def params(args: argparse.Namespace) -> list[str]:
    out = list(args.param)
    ingest = getattr(args, "ingest", None)
    if ingest:
        out.append(f"ingest.mode={INGEST_MODES[ingest]}")
    if getattr(args, "stream_concurrency", None):
        out.append(f"ingest.stream_concurrency={args.stream_concurrency}")
    return out


def profile(args: argparse.Namespace) -> str | None:
    """--index flat -> the "flat" profile; --index hnsw -> --profile or the automatic HNSW choice."""
    if args.profile:
        return args.profile
    return "flat" if args.index == "flat" else None


def resolved(args: argparse.Namespace, require_file: bool = True) -> Resolved:
    return resolve(args.dataset, profile(args), params(args), args.allow_oversize, require_file=require_file)


def main(fn: Callable[[], None]) -> None:
    """Run fn; configuration errors exit with 2, everything else with 1."""
    try:
        fn()
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        traceback.print_exc()
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
