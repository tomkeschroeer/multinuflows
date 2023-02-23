import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import hydra
import logging
import pytorch_lightning as pl
from omegaconf import DictConfig

from mattstools.hydra_utils import (
    instantiate_collection,
    log_hyperparameters,
    reload_original_config,
    save_config,
    print_config,
)

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=root / "configs", config_name="train.yaml")  # type: ignore
def main(cfg: DictConfig) -> None:

    # Check if the original config should be reloaded and print
    if cfg.full_resume:
        cfg = reload_original_config(cfg)
    print_config(cfg)

    if cfg.seed:
        log.info(f"Setting seed to: {cfg.seed}")
        pl.seed_everything(cfg.seed, workers=True)

    log.info("Instantiating the data module")
    datamodule = hydra.utils.instantiate(cfg.datamodule)

    log.info("Instantiating the model")
    model = hydra.utils.instantiate(
        cfg.model, dims=datamodule.dims, prior_weight=1 / datamodule.n_train_samples
    )
    log.info(model)

    log.info("Instantiating all callbacks")
    callbacks = instantiate_collection(cfg.callbacks)

    log.info("Instantiating the loggers")
    loggers = instantiate_collection(cfg.loggers)

    log.info("Instantiating the trainer")
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=loggers)

    if loggers:
        log.info("Logging all hyperparameters")
        log_hyperparameters(cfg, model, trainer)

    log.info("Saving config so job can be resumed")
    save_config(cfg)

    if cfg.train:
        log.info("Starting training!")
        trainer.fit(model, datamodule, ckpt_path=cfg.ckpt_path)

    if cfg.test:
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path or cfg.ckpt_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model, datamodule, ckpt_path=ckpt_path)



if __name__ == "__main__":
    main()
