"""Make some plots to test the ptmiss evaluation"""

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)
import hydra
import logging
import numpy as np
from omegaconf import DictConfig

from mattstools.hydra_utils import print_config
from mattstools.plotting import plot_corr_heatmaps, plot_multi_hists

log = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path=root / "configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:

    # Load the datamodule using the same config
    log.info("Instantiating the data module")
    datamodule = hydra.utils.instantiate(cfg.datamodule)
    data = datamodule.train_set.dataset

    # Get the true met from the neutrino sum
    true_met = np.sum(data.nu.reshape(-1, 2, 3), axis=-2)[..., :2]

    # Plot the distributions of met and the neutrino totals
    for i, lab in zip([0, 1], ["x", "y"]):
        plot_corr_heatmaps(
            true_met[..., i],
            data.met[..., i],
            np.linspace(-200, 200, 50),
            rf"True $p_{lab}^{{mis}}$",
            rf"$p_{lab}^{{miss}}$",
            path=f"plots/met_{lab}_corr",
        )

    # Plot the marginals of met and neutrino
    plot_multi_hists(
        [true_met, data.met],
        ["Truth", "Reconstructed"],
        [r"$p_x^{mis}$", r"$p_y^{mis}$"],
        path=f"plots/met_marginals",
    )



if __name__ == "__main__":
    main()