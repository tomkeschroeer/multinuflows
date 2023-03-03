from pathlib import Path

import pyrootutils

from mattstools.mattstools.torch_utils import to_np

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging

import h5py
import hydra
import torch as T
from omegaconf import DictConfig

from mattstools.mattstools.hydra_utils import reload_original_config

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=root / "configs", config_name="export.yaml")
def main(cfg: DictConfig) -> None:
    log.info("Loading run information")
    orig_cfg = reload_original_config(cfg, get_best=True)

    log.info("Loading best checkpoint")
    model_class = hydra.utils.get_class(orig_cfg.model._target_)
    model = model_class.load_from_checkpoint(orig_cfg.ckpt_path)

    # Cycle through the datasets and create the dataloader
    for dataset in cfg.datasets:

        log.info(f"Instantiating the data module for {dataset}")
        orig_cfg.datamodule.test_conf.data_dir = cfg.data_dir
        orig_cfg.datamodule.test_conf.file_list = [dataset]
        datamodule = hydra.utils.instantiate(orig_cfg.datamodule)

        log.info("Instantiating the trainer")
        trainer = hydra.utils.instantiate(orig_cfg.trainer)

        log.info("Running the prediction loop")
        outputs = trainer.predict(model=model, datamodule=datamodule)

        log.info("Combining predictions across dataset")
        keys = list(outputs[0].keys())
        comb_dict = {key: T.vstack([o[key] for o in outputs]) for key in keys}

        log.info("Saving Outputs")
        Path("outputs").mkdir(exist_ok=True, parents=True)
        with h5py.File(f"Outputs/{dataset}_test.h5", mode="w") as file:
            for key in keys:
                file.create_dataset(key, data=to_np(comb_dict[key]))


if __name__ == "__main__":
    main()
