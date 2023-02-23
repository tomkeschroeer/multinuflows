import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import argparse
import os
from functools import partialmethod
from pathlib import Path

import hydra
import torch as T
import yaml
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from tqdm import tqdm

from src.models.nuflows import NeutrinoFlow

tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)


def get_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_dir",
        type=str,
        default="/home/users/l/leighm/scratch/Saved_Networks/NuFlows/Dilepton/nu_flows",
        help="Path to directory where the model and its checkpoints are saved.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="2022-11-30_14-05-25",
        help="Name of the model to load for generation.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/users/l/leighm/scratch/NuFlowOutputs/dilepton/",
        help="Path to directory where generated jets will be saved.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2000,
        help="Batch size for generation, used in the test loop.",
    )

    args = parser.parse_args()
    return args


def find_best_checkpoint(model_path: str) -> str:
    return str(
        sorted(Path(model_path, "checkpoints").glob("*.ckpt"), key=os.path.getmtime)[-1]
    )


def main() -> None:

    # Load the network checkpoint
    args = get_args()

    # Load the configuration
    full_path = Path(args.model_dir, args.model_name)
    cfg = OmegaConf.load(full_path / "full_config.yaml")

    # Load the model
    ckpt_path = find_best_checkpoint(full_path)
    model = NeutrinoFlow.load_from_checkpoint(ckpt_path)
    model.export_dir = args.output_dir

    # Make the directory to hold the generated jets
    output_path = Path(args.output_dir) / args.model_name
    output_path.mkdir(exist_ok=True, parents=True)

    # Modify the datamodule to read from the test set
    cfg.datamodule.train_conf.file_list = ["events_0_selected.h5"]
    datamodule = hydra.utils.instantiate(cfg.datamodule)

    # Load the trainer to facilitate data manegement and run test loop
    trainer = Trainer(accelerator="auto", devices=1)
    trainer.test(model, datamodule)


if __name__ == "__main__":
    main()
