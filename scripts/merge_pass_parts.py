"""Bring the outputs of run_checkpoint_pass.py into the layout the figure scripts read.

For each chain of a chains file: a chain split over jobs (<prefix><chain>-p0, -p1, ...) is joined into
<prefix><chain>, as if one job had run it: the records of steps, weights, shares and loss sorted by step, the
files of steps/ and final.safetensors linked. Then <prefix>shares/<chain>.jsonl collects the update shares of
every chain, the input of plot_update_shares.py.

  python scripts/merge_pass_parts.py logs/pass olmo3-32b- --config configs/olmo3_32b_chains.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

FILES = ("steps.jsonl", "weights.jsonl", "shares.jsonl", "loss.jsonl")


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            out.append(json.loads(line))
        except ValueError:      # half a line from a job that was stopped while writing
            pass
    return out


def join(parts: list[Path], target: Path) -> None:
    target.mkdir(exist_ok=True)
    (target / "steps").mkdir(exist_ok=True)
    for name in FILES:
        seen: dict[int, dict] = {}
        for part in parts:
            for record in records(part / name):
                seen.setdefault(record["step"], record)
        (target / name).write_text("".join(json.dumps(seen[step]) + "\n" for step in sorted(seen)))
    for part in parts:
        for file in (part / "steps").glob("*.safetensors"):
            link = target / "steps" / file.name
            if not link.exists():
                link.symlink_to(os.path.relpath(file, link.parent))
    final = target / "final.safetensors"
    if not final.exists() and (parts[0] / "final.safetensors").exists():
        final.symlink_to(os.path.relpath(parts[0] / "final.safetensors", target))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="folder that holds the run folders")
    parser.add_argument("prefix", help="run folders are <prefix><chain name><suffix>[-p<i>]")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-shares", action="store_true", help="no <prefix>shares folder (Pythia)")
    args = parser.parse_args(argv)
    root = Path(args.results)
    shares = root / f"{args.prefix}shares"
    if not args.no_shares:
        shares.mkdir(exist_ok=True)
    for chain in json.loads(Path(args.config).read_text())["chains"]:
        whole = root / f"{args.prefix}{chain['name']}{args.suffix}"
        parts = sorted(root.glob(f"{whole.name}-p[0-9]*"), key=lambda p: int(p.name.rsplit("-p", 1)[1]))
        if not parts and not whole.is_dir():
            continue
        if parts:
            join(parts, whole)
        found = [r for r in records(whole / "shares.jsonl") if "shares" in r]
        if found and not args.no_shares:
            (shares / f"{chain['name']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in found))
        print(f"{whole.name}: {len(records(whole / 'steps.jsonl'))} of {len(chain['points'])} points"
              + (f" from {len(parts)} parts" if parts else ""))


if __name__ == "__main__":
    main()
