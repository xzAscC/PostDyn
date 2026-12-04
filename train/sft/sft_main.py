"""verl's SFT trainer, reading the training file in order instead of shuffling it.

Both runs then see the same problems at each step (the on-policy run uses data.shuffle=False).
Usage: torchrun ... -m sft.sft_main <hydra overrides of sft_trainer_engine>
"""

from torch.utils.data import DistributedSampler

import verl.trainer.sft_trainer as sft_trainer


class InOrderSampler(DistributedSampler):
    def __init__(self, *args, shuffle: bool = True, **kwargs) -> None:
        super().__init__(*args, shuffle=False, **kwargs)


sft_trainer.DistributedSampler = InOrderSampler

if __name__ == "__main__":
    sft_trainer.main()
