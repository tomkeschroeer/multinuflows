import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging

import hydra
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
        print(outputs)

        # log.info("Combining predictions across dataset")
        # keys = list(outputs[0].keys())
        # comb_dict = {key: T.vstack([o[key] for o in outputs]) for key in keys}

        # output_path.mkdir(exist_ok=True, parents=True)

        # # Modify the datamodule to read from the test set
        # cfg.datamodule.train_conf.file_list = ["events_0_selected.h5"]
        # datamodule = hydra.utils.instantiate(cfg.datamodule)

        # # Load the trainer to facilitate data manegement and run test loop
        # trainer = Trainer(accelerator="auto", devices=1)
        # trainer.test(model, datamodule)


if __name__ == "__main__":
    main()
