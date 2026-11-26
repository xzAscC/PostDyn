"""Write model.safetensors beside pytorch_model.bin for the revisions of a list file that name that file.

Some repos hold their weights only as a pickle (pytorch_model.bin). The analysis scripts read safetensors, so
for each line "<repo> <revision> pytorch_model.bin" of the list (see download_revisions.py) the tensors of the
pickle are saved once, unchanged, as model.safetensors in the same snapshot folder of the Hugging Face cache.
The pickle is read with weights_only=True: tensors only, no code.
Usage: convert_bin_checkpoints.py <list file>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def convert(folder: Path) -> bool:
    """Write folder/model.safetensors from folder/pytorch_model.bin; False if it is there already."""
    target = folder / "model.safetensors"
    if target.exists():
        return False
    state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    temporary = folder / "model.safetensors.tmp"
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(temporary))
    _ = temporary.replace(target)
    return True


def main(argv: list[str] | None = None) -> None:
    from huggingface_hub.constants import HF_HUB_CACHE

    (listing,) = argv if argv is not None else sys.argv[1:]
    for line in Path(listing).read_text().splitlines():
        repo, revision, *more = line.split() if line.strip() and not line.startswith("#") else ("", "")
        if "pytorch_model.bin" not in more:
            continue
        cache = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
        folder = cache / "snapshots" / (cache / "refs" / revision).read_text().strip()
        print(f"{repo}@{revision}: {'converted' if convert(folder) else 'already converted'}", flush=True)


if __name__ == "__main__":
    main()
