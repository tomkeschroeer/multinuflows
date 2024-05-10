from pathlib import Path

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging

import h5py
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf

from mltools.mltools.hydra_utils import reload_original_config_combine
from mltools.mltools.torch_utils import to_np
import torch as T

from src.models.combined_model import CombinedModel

log = logging.getLogger(__name__)


@hydra.main(
    version_base=None, config_path=str(root / "configs"), config_name="combine_nets.yaml"#  ["export_one.yaml", "export_two.yaml", "export_three.yaml", "export_four.yaml"]
)
def main(cfg: DictConfig) -> None:
    log.info("Loading run information")
    models = []
    datamodules = []
    trainer = []
    for config in cfg.configs:
        comb_conf = OmegaConf.load(Path(f"../configs/{config}"))
        export_conf = reload_original_config_combine(comb_conf, get_best=True, network=comb_conf.network_name)
        log.info("Loading best checkpoint")
        model_class = hydra.utils.get_class(export_conf.model._target_)
        model = model_class.load_from_checkpoint(export_conf.ckpt_path)
        models.append(model)
        datamodules.append(export_conf.datamodule._target_)
        trainer.append(export_conf.trainer._target_)

    if len(np.unique(datamodules)) != 1:
        ValueError("All datamodules must be the same. Found: ", np.unique(datamodules))

    if len(np.unique(trainer)) != 1:
        ValueError("All trainers must be the same. Found: ", np.unique(trainer))

    model = CombinedModel(models)
    for dataset in cfg.datasets:
        export_conf.datamodule.test_conf.file_list = [dataset]
        datamodule = hydra.utils.instantiate(export_conf.datamodule)
        log.info("Instantiating the trainer")
        export_conf.trainer["enable_progress_bar"] = True
        trainer = hydra.utils.instantiate(export_conf.trainer)
        log.info("Running the prediction loop")
        outputs = trainer.predict(model=model, datamodule=datamodule)
        log.info("Combining predictions across dataset")
        keys_dataset = list(outputs[0].keys())        
        print(f"keys_dataset = {keys_dataset}")
        comb_dict = {}
        for key_d in keys_dataset:
            keys_nu = list(outputs[0][key_d].keys())
            print(f"keys_nu = {keys_nu}")
            for key_nu in keys_nu:
                if isinstance(outputs[0][key_d][key_nu], dict):
                    n_keys =  outputs[0][key_d][key_nu].keys()
                    for k in n_keys:
                        comb_dict[f"{key_nu}_{key_d}_{k}"] = T.vstack([o[key_d][key_nu][k] for o in outputs])
                else:
                    comb_dict[f"{key_nu}_{key_d}"] = T.vstack([o[key_d][key_nu] for o in outputs])
        log.info("Saving Outputs")
        Path("outputs").mkdir(exist_ok=True, parents=True)
        dataset_name = dataset.replace(".h5", "")
        with h5py.File(f"outputs/{dataset_name}_combined.h5", mode="w") as file:
            for key_d in comb_dict.keys():
                file.create_dataset(f"{key_d}", data=to_np(comb_dict[key_d]))

if __name__ == "__main__":
    main()