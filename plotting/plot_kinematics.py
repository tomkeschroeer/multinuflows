import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from pathlib import Path

import h5py
import hydra
import numpy as np
import numpy.lib.recfunctions as rf
from dotmap import DotMap
from hydra.utils import instantiate
from omegaconf import DictConfig

from mattstools.mattstools.plotting import plot_corr_heatmaps, plot_multi_hists_2
from src.datamodules.physics import Mom4Vec


def plot_reconstructions(
    neutrino_list: list, particles: list, plot_info: list, plot_dir: Path
):
    # Use dotmaps they are much easier
    plot_info = [DotMap(**d) for d in plot_info]

    for info in plot_info:

        if info.name == "del_eta":

            plot_multi_hists_2(
                data_list=[
                    np.abs(nu[particles[0]].eta - nu[particles[1]].eta)
                    for nu in neutrino_list
                ],
                data_labels=[nu.label for nu in neutrino_list],
                col_labels=info.label,
                path=plot_dir / f"{particles[0]}_{particles[1]}_del_eta.png",
                do_err=True,
                bins=info.bins,
                do_ratio_to_first=True,
                hist_kwargs=[nu.hist_kwargs for nu in neutrino_list],
                err_kwargs=[nu.err_kwargs for nu in neutrino_list],
                **info.plt_config,
            )

        else:

            # Plot the neutrino kinematics for each variable
            for part in particles:
                # Plot the kinematics
                plot_multi_hists_2(
                    data_list=[getattr(nu[part], info.name) for nu in neutrino_list],
                    data_labels=[nu.label for nu in neutrino_list],
                    col_labels=info.label,
                    path=plot_dir / f"{part}_{info.name}.png",
                    do_err=True,
                    bins=info.bins,
                    do_ratio_to_first=True,
                    hist_kwargs=[nu.hist_kwargs for nu in neutrino_list],
                    err_kwargs=[nu.err_kwargs for nu in neutrino_list],
                    **info.plt_config,
                )

                # Plot the correlation plots
                for nu in neutrino_list:
                    # Repeat the tru_data for the multi sampled methods
                    tru_data = getattr(neutrino_list[0][part], info.name)
                    rec_data = getattr(nu[part], info.name)
                    tru_data = np.repeat(tru_data, rec_data.shape[-2], -2)

                    # Sanitize the label
                    label = nu.label.translate(str.maketrans("", "", r"^ \{\}\\$[]"))

                    plot_corr_heatmaps(
                        x_vals=tru_data,
                        y_vals=rec_data,
                        xlabel=neutrino_list[0].label + " " + info.label,
                        ylabel=nu.label + " " + info.label,
                        bins=info.bins,
                        path=plot_dir / f"{part}_{info.name}_{label}.png",
                    )


def read_dilepton_file(file_path: Path, require_tops: bool = False) -> DotMap:
    """Reads in data from an HDF file, returning the collection of information
    as a DotMap object."""

    # Read the delphes table as a dotmap object
    file_data = DotMap()
    with h5py.File(file_path, "r") as f:
        table = f["delphes"]
        for key in table.keys():
            try:
                file_data[key] = rf.structured_to_unstructured(table[key][:])
            except Exception:
                file_data[key] = table[key][:]

            # Neutrinos has superfluous PDGID at the front which must be removed
            # They also don't have energy!
            if key == "neutrinos":
                file_data[key] = file_data[key][..., 1:4]

            # Leptons need to be ordered particle/antiparticle just like neutrino
            if key == "leptons":
                order = np.argsort(file_data[key][..., -2])  # orders by charge
                order = np.expand_dims(order, -1)
                file_data[key] = np.take_along_axis(file_data[key], order, axis=1)

    # Change the particle entries to 4 vector objects
    for key in ["MET", "neutrinos", "leptons", "jets"]:
        if key in list(file_data.keys()):
            file_data[key] = Mom4Vec(file_data[key], is_cartesian=False)
            file_data[key].to_cartesian()

    # Apply a mask to the data
    if require_tops:
        has_top = (file_data.jets_indices == 0).sum(axis=-1).astype("bool")
        has_antitop = (file_data.jets_indices == 1).sum(axis=-1).astype("bool")
        has_both = has_top & has_antitop
        for key in list(file_data.keys()):
            if key == "truth_quarks":  # Truth quarks has an odd shape????
                continue
            file_data[key] = file_data[key][has_both]
        file_data.top_mask = has_both
    else:
        file_data.top_mask = np.full(len(file_data[key]), True)

    return file_data


@hydra.main(
    version_base=None,
    config_path=str(root / "configs"),
    config_name="dilepton_plots.yaml",
)
def main(cfg: DictConfig) -> None:
    cfg = instantiate(cfg)

    # Load the event data from the file
    file_data = read_dilepton_file(Path(cfg.data_dir, cfg.data_file), cfg.require_tops)

    # Convert the network into a dotmap for simpler notation down the line
    neutrino_list = [DotMap(**d) for d in cfg.neutrino_list]

    # Load the network data
    for model in neutrino_list:
        with h5py.File(Path(model.path, "outputs", cfg.data_file), "r") as f:
            data = f["gen_nu"][:, : model.n_samples]
            data = data[file_data.top_mask]  # Masking after is quicker somehow
            model.nu = Mom4Vec(data[:, :, 0])
            model.anti_nu = Mom4Vec(data[:, :, 1])
            model.log_probs = f["log_prob"][file_data.top_mask, : model.n_samples]
            if model.use_mode:
                idx = np.arange(len(model.nu))
                argmax = model.log_probs.argmax(axis=-1)
                model.nu = model.nu[idx, argmax][:, None]
                model.anti_nu = model.anti_nu[idx, argmax][:, None]
                model.log_probs = model.log_probs[idx, argmax][:, None]

    # Add the truth nutrinos to the list
    neutrino_list.insert(
        0,
        DotMap(
            {
                "name": "truth_nu",
                "label": "truth",
                "n_samples": 1,
                "path": "",
                "nu": Mom4Vec(file_data.neutrinos.mom[:, None, 0, :]),
                "anti_nu": Mom4Vec(file_data.neutrinos.mom[:, None, 1, :]),
                "hist_kwargs": {"color": "grey", "fill": True, "alpha": 1},
                "err_kwargs": {"color": "grey", "hatch": "///"},
            }
        ),
    )

    # Create the plotting folder
    plot_dir = Path(cfg.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Define the bins for the 1D neutrino marginals
    plot_reconstructions(
        neutrino_list,
        ["nu", "anti_nu"],
        cfg.nu_plots,
        plot_dir,
    )

    # Create the W bosons for each of the neutrinos
    for part in ["nu", "anti_nu"]:
        # Pull out the appropriate lepton from the file
        idx = 1 if part == "nu" else 0
        lep = file_data.leptons[:, idx : idx + 1]

        # Create the Ws for each of the neutrino types
        for nu in neutrino_list:
            nu[f"W_{part}"] = lep + nu[part]

    # Plot the W and W-
    plot_reconstructions(
        neutrino_list,
        ["W_nu", "W_anti_nu"],
        cfg.w_plots,
        plot_dir,
    )

    # Create the top quarks for each of the neutrinos using the correct assoc
    for part in ["nu", "anti_nu"]:

        # Pull out the appropriate bjet from the file
        b_idx = 0 if part == "nu" else 1
        bjet = file_data.jets[file_data.jets_indices == b_idx][:, None]

        # Create the tops for each of the neutrino types
        for nu in neutrino_list:
            nu[f"top_{part}"] = nu[f"W_{part}"] + bjet

    # Plot the top and anti-top
    plot_reconstructions(
        neutrino_list,
        ["top_nu", "top_anti_nu"],
        cfg.top_plots,
        plot_dir,
    )


if __name__ == "__main__":
    main()
