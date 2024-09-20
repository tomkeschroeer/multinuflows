from pathlib import Path
import sys
import pyrootutils
import os

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from sample_nums import (
    sample_numbers_mc16, sample_numbers_mc20, sample_numbers_mc20_tom, sample_numbers_zprime,
    var_names_mc16, var_names_mc20, var_names_mc20_tom, var_names_zprime,
    base_dir_mc16, base_dir_mc20, base_dir_mc20_tom, base_dir_zprime
)

import logging

import h5py
import hydra
import torch as T
from omegaconf import DictConfig
import argparse

from mltools.mltools.hydra_utils import reload_original_config
from mltools.mltools.torch_utils import to_np

log = logging.getLogger(__name__)
set_manually=False
try:
    parser = argparse.ArgumentParser()
    parser.add_argument('--sampleconfig', metavar='FEATURE', type=int, required=True,
                        help='sampleconfig')
    parser.add_argument('--mc', metavar='FEATURE', type=str, required=True,
                        help='which samples are used')
    args = parser.parse_args()
    num = args.sampleconfig
    mc = args.mc
    set_manually=True

except:
    mc = snakemake.params.mc
    sample_config = snakemake.input[0]
    print(snakemake.input)
    print(snakemake.wildcards)
    sample_name = snakemake.wildcards["sample"]
output_dir = f"outputs/outputs_h5_{mc}"

if mc == "mc16":
    sample_numbers = sample_numbers_mc16
    var_names = var_names_mc16
    base_dir = base_dir_mc16
elif mc == "mc20":
    sample_numbers = sample_numbers_mc20
    var_names = var_names_mc20
    base_dir = base_dir_mc20
elif mc == "mc23":
    sample_numbers = sample_numbers_mc20_tom
    var_names = var_names_mc20_tom
    base_dir = base_dir_mc20_tom
elif mc == "mczprime":
    sample_numbers = sample_numbers_zprime
    var_names = var_names_zprime
    base_dir= base_dir_zprime
else:
    raise ValueError("Invalid mc option. Choose from 'mc16', 'mc20', 'mc20_tom', 'mczprime'")

if set_manually:
    sample_name = sample_numbers[num]
# @hydra.main(
#     version_base=None, config_path=str(root / "configs"), config_name="export.yaml"
# )
def main(): #cfg: DictConfig) -> None:
    log.info("Loading run information")
    orig_cfg = reload_original_config(path="/home/users/s/schroeer/PhD_scripts/wrapper2/nuflows/configs/", file_name="old_conf.yaml", ckpt_flag="*best*")  # TODO: Change this to best

    log.info("Loading best checkpoint")
    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    model_class = hydra.utils.get_class(orig_cfg.model._target_)
    model = model_class.load_from_checkpoint(orig_cfg.ckpt_path, map_location=device)

    # Use the export batch size
    # orig_cfg.datamodule.loader_conf.batch_size  = cfg.batch_size

    # Cycle through the datasets and create the dataloader
    for dataset in orig_cfg.datasets:
        dataset = f"{sample_name}{dataset}"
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
    # Path("outputs").mkdir(exist_ok=True, parents=True)

    Path(output_dir).mkdir(exist_ok=True, parents=True)
    name = dataset.replace(".h5","")
    with h5py.File(f"{output_dir}/{name}.h5", mode="w") as file:
        for key in comb_dict.keys():
            file.create_dataset(key, data=to_np(comb_dict[key]))


if __name__ == "__main__":
    main()
