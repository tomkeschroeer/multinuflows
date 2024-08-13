from pathlib import Path

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging

import h5py
import hydra
import torch as T
from omegaconf import DictConfig

from mltools.mltools.hydra_utils import reload_original_config
from mltools.mltools.torch_utils import to_np

log = logging.getLogger(__name__)


@hydra.main(
    version_base=None, config_path=str(root / "configs"), config_name="export_toms_allord.yaml"
)
def main(cfg: DictConfig) -> None:
    log.info("Loading run information")
    orig_cfg = reload_original_config(path="/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/", ckpt_flag="*best*")  # TODO: Change this to best
    # orig_cfg = reload_original_config(path="/home/users/s/schroeer/PhD_scripts/wrapper_bsm4t_nuflows/nuflows/configs/", file_name="old_conf.yaml", ckpt_flag="*last*")
    
    log.info("Loading best checkpoint")
    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    model_class = hydra.utils.get_class(orig_cfg.model._target_)
    model = model_class.load_from_checkpoint(orig_cfg.ckpt_path, map_location=device)

    # Use the export batch size
    # orig_cfg.datamodule.loader_conf.batch_size  = cfg.batch_size

    # Cycle through the datasets and create the dataloader
    for dataset in orig_cfg.datasets:
        log.info(f"Instantiating the data module for {dataset}")
        orig_cfg.datamodule.test_conf.file_list = [dataset]
        datamodule = hydra.utils.instantiate(orig_cfg.datamodule)

        log.info("Instantiating the trainer")
        orig_cfg.trainer["enable_progress_bar"] = True
        orig_cfg.trainer["logger"] = False  # Prevents a lightning_logs folder
        trainer = hydra.utils.instantiate(orig_cfg.trainer)

        log.info("Running the prediction loop")
        outputs = trainer.predict(model=model, datamodule=datamodule)

        log.info("Combining predictions across dataset")
        keys = list(outputs[0].keys())
        comb_dict = {}
        keys = ['n_neutrinos_0', 'n_neutrinos_1', 'n_neutrinos_2', 'n_neutrinos_3']
        sdkeys = ['neutrino_0', 'neutrino_1', 'neutrino_2', 'neutrino_3', 'log_probs', 'evtNum']
        for key in keys:
            for sdkey in sdkeys:
                key_sdkey_data = []
                for o in outputs:
                    data = o.get(key, {}).get(sdkey, None)
                    if data is not None:
                        key_sdkey_data.append(data)
                if len(key_sdkey_data) != 0:
                    if sdkey == 'evtNum':
                        comb_dict[f"{key}_{sdkey}"] = T.concatenate(key_sdkey_data)
                    else:
                        comb_dict[f"{key}_{sdkey}"] = T.vstack(key_sdkey_data)

        log.info("Saving Outputs")
        Path("outputs").mkdir(exist_ok=True, parents=True)
        Path("outputs_test_export").mkdir(exist_ok=True, parents=True)
        name = dataset.replace(".h5","")
        with h5py.File(f"outputs_test_export/{name}_evt.h5", mode="w") as file:
            for key in comb_dict.keys():
                file.create_dataset(key, data=to_np(comb_dict[key]))


if __name__ == "__main__":
    main()
