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

from mattstools.mattstools.plotting import (
    plot_corr_heatmaps,
    plot_multi_hists_2,
    plot_profiles,
)
from src.datamodules.physics import Mom4Vec


def get_var(nu_dict: DotMap, var_key: str):
    if var_key == "nu_del_eta":
        return np.abs(nu_dict.nu.eta - nu_dict.anti_nu.eta)
    if var_key == "W_del_eta":
        return np.abs(nu_dict.W_plus.eta - nu_dict.W_minus.eta)
    if var_key == "top_del_eta":
        return np.abs(nu_dict.top.eta - nu_dict.anti_top.eta)
    raise ValueError("Unknown variable: ", var_key)


def plot_extra_vars(neutrino_list: list, plot_info: list, plot_dir: Path) -> None:
    # Use dotmaps they are much easier
    plot_info = [DotMap(**d) for d in plot_info]
    for info in plot_info:
        plot_multi_hists_2(
            data_list=[get_var(nu, info.name) for nu in neutrino_list],
            data_labels=[nu.label for nu in neutrino_list],
            col_labels=info.label,
            path=plot_dir / f"{info.name}.png",
            do_err=True,
            bins=info.bins,
            do_ratio_to_first=True,
            hist_kwargs=[nu.hist_kwargs for nu in neutrino_list],
            err_kwargs=[nu.err_kwargs for nu in neutrino_list],
            **info.plt_config,
        )

        # # Plot the correlation plots
        # for nu in neutrino_list:
        #     # Repeat the tru_data for the multi sampled methods
        #     tru_data = getattr(neutrino_list[0][part], info.name)
        #     rec_data = getattr(nu[part], info.name)
        #     tru_data = np.repeat(tru_data, rec_data.shape[-2], -2)

        #     plot_corr_heatmaps(
        #         x_vals=tru_data,
        #         y_vals=rec_data,
        #         xlabel=neutrino_list[0].label + " " + info.label,
        #         ylabel=nu.label + " " + info.label,
        #         bins=info.bins,
        #         path=plot_dir / f"{part}_{info.name}_{nu.name}.png",
        #     )


def plot_reconstructions(
    neutrino_list: list,
    particles: list,
    plot_info: list,
    plot_dir: Path,
    mask: np.ndarray,
) -> None:

    # Use dotmaps they are much easier
    plot_info = [DotMap(**d) for d in plot_info]
    for info in plot_info:

        # Plot the neutrino kinematics for each variable
        for part in particles:
            print(f"{part}: {info.name}")

            # Plot the kinematics
            plot_multi_hists_2(
                data_list=[getattr(nu[part][mask], info.name) for nu in neutrino_list],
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

            # Also plot the residuals (delta to truth)
            tru_data = getattr(neutrino_list[0][part][mask], info.name)
            rec_list = [
                getattr(nu[part][mask], info.name) - tru_data
                for nu in neutrino_list[1:]
            ]

            plot_multi_hists_2(
                data_list=rec_list,
                data_labels=[nu.label for nu in neutrino_list[1:]],
                col_labels="Rec - " + info.label + "Truth " + info.label,
                path=plot_dir / f"{part}_{info.name}_resid.png",
                do_err=True,
                bins=50,
                do_ratio_to_first=False,
                hist_kwargs=[nu.hist_kwargs for nu in neutrino_list[1:]],
                err_kwargs=[nu.err_kwargs for nu in neutrino_list[1:]],
                **info.plt_config,
            )

            # Plot the ratio to truth profiles
            rec_list = [getattr(nu[part][mask], info.name) for nu in neutrino_list]
            rec_list = [rec - tru_data for rec in rec_list]
            tru_list = [np.repeat(tru_data, rec.shape[-2], -2) for rec in rec_list]
            rec_list = [rec.flatten() for rec in rec_list]
            tru_list = [tru.flatten() for tru in tru_list]

            plot_profiles(
                x_list=tru_list,
                y_list=rec_list,
                data_labels=[nu.label for nu in neutrino_list],
                ylabel="Rec - Truth",
                xlabel=f"Truth {info.label}",
                bins=info.bins(),
                hist_kwargs=[nu.hist_kwargs for nu in neutrino_list],
                err_kwargs=[nu.err_kwargs for nu in neutrino_list],
                path=plot_dir / f"{part}_{info.name}_profile.png",
            )

            # Plot the correlation plots
            for nu in neutrino_list:
                # Repeat the tru_data for the multi sampled methods
                tru_data = getattr(neutrino_list[0][part][mask], info.name)
                rec_data = getattr(nu[part][mask], info.name)
                tru_data = np.repeat(tru_data, rec_data.shape[-2], -2)
                rec_data = np.squeeze(rec_data)
                tru_data = np.squeeze(tru_data)

                plot_corr_heatmaps(
                    x_vals=tru_data,
                    y_vals=rec_data,
                    xlabel=neutrino_list[0].label + " " + info.label,
                    ylabel=nu.label + " " + info.label,
                    bins=info.bins,
                    path=plot_dir / f"{part}_{info.name}_{nu.name}.png",
                )


def read_dilepton_file(file_path: Path) -> DotMap:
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

    # Count the number of b quarks matched to the jets in the data
    has_b = (file_data.jets_indices == 0).sum(axis=-1).astype("bool")
    has_bbar = (file_data.jets_indices == 1).sum(axis=-1).astype("bool")
    file_data.has_both_bs = has_b & has_bbar

    # Count the number of btagged jets
    file_data.at_least_two_bjets = file_data.jets.oth.sum(axis=(-1, -2)) >= 2

    return file_data


@hydra.main(
    version_base=None,
    config_path=str(root / "configs"),
    config_name="dilepton_plots.yaml",
)
def main(cfg: DictConfig) -> None:
    cfg = instantiate(cfg)

    # Load the event data from the file
    file_data = read_dilepton_file(Path(cfg.data_dir, cfg.data_file))

    # Convert the network into a dotmap for simpler notation down the line
    neutrino_list = [DotMap(d) for d in cfg.neutrino_list]

    # Load the network data
    for model in neutrino_list:
        with h5py.File(Path(model.path, "outputs", cfg.data_file), "r") as f:
            data = f["gen_nu"][:, : model.n_samples]
            model.nu = Mom4Vec(data[:, :, 0])
            model.anti_nu = Mom4Vec(data[:, :, 1])
            model.log_probs = f["log_prob"][:, : model.n_samples]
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
                "hist_kwargs": {"color": "grey", "fill": True, "alpha": 0.5},
                "err_kwargs": {"color": "grey", "hatch": "///"},
            }
        ),
    )

    # Build the mask from the three tiers
    mask = np.full(len(file_data.MET), True)
    if cfg.both_bs:
        mask = mask & file_data.has_both_bs
        print(f"Sel events which have both quarks: {mask.sum()/len(mask)}")
    if cfg.two_bjets:
        mask = mask & file_data.at_least_two_bjets
        print(f"Sel events which have two btagged jets: {mask.sum()/len(mask)}")
    if cfg.nu_w_sol:
        is_nu_w = [nu.name == "nu_weighting" for nu in neutrino_list]
        if np.any(is_nu_w):
            nuw_idx = np.argmax(is_nu_w)
        else:
            raise ValueError("Can't make a selection on neutrino weight solutions!")
        has_nuw = np.squeeze(neutrino_list[nuw_idx].log_probs) != 0
        if cfg.nu_w_sol == 1:
            mask = mask & has_nuw
            print(f"Sel events which have a NW solution: {mask.sum()/len(mask)}")
        else:
            mask = mask & (~has_nuw)
            del neutrino_list[nuw_idx]  # Remove neutrino weighting
            print(f"Sel events which have no NW solution: {mask.sum()/len(mask)}")

    # Create the plotting folder
    name = f"bquark_{cfg.both_bs}_bjet_{cfg.two_bjets}_nuw_{cfg.nu_w_sol}"
    plot_dir = Path(cfg.plot_dir, name)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Define the bins for the 1D neutrino marginals
    if cfg.do_nu_plots:
        plot_reconstructions(
            neutrino_list,
            ["nu", "anti_nu"],
            cfg.nu_plots,
            plot_dir,
            mask,
        )

    # Create the W bosons for each of the neutrinos
    for part in ["nu", "anti_nu"]:
        # Pull out the appropriate lepton from the file
        idx = 1 if part == "nu" else 0
        lep = file_data.leptons[:, idx : idx + 1]

        # Create the Ws for each of the neutrino types
        for nu in neutrino_list:
            name = "W_plus" if part == "nu" else "W_minus"
            nu[name] = lep + nu[part]

    # Plot the W and W-
    if cfg.do_W_plots:
        plot_reconstructions(
            neutrino_list,
            ["W_plus", "W_minus"],
            cfg.w_plots,
            plot_dir,
            mask,
        )

    # Create the top quarks for each of the neutrinos using the correct assoc
    if cfg.both_bs:
        for part in ["nu", "anti_nu"]:

            # Pull out the appropriate bjet from the file
            b_idx = 0 if part == "nu" else 1
            b_loc = file_data.jets_indices == b_idx
            bjet = np.zeros((len(file_data.MET), 1, 4))
            bjet[np.any(b_loc, axis=-1)] = file_data.jets[b_loc].mom[:, None]
            bjet = Mom4Vec(bjet)

            # Create the tops for each of the neutrino types
            for nu in neutrino_list:
                w_name = "W_plus" if part == "nu" else "W_minus"
                name = "top" if part == "nu" else "anti_top"
                nu[name] = nu[w_name] + bjet

        # Plot the top and anti-top
        if cfg.do_top_plots:
            plot_reconstructions(
                neutrino_list,
                ["top", "anti_top"],
                cfg.top_plots,
                plot_dir,
                mask,
            )

        # Create the overall ttbar system
        for nu in neutrino_list:
            nu.ttbar = nu.top + nu.anti_top

        # Plot the ttbar system
        if cfg.do_ttbar_plots:
            plot_reconstructions(
                neutrino_list,
                ["ttbar"],
                cfg.ttbar_plots,
                plot_dir,
                mask,
            )

    # Plot the extra variables for 1D
    if cfg.do_extra_plots:
        plot_extra_vars(
            neutrino_list,
            cfg.extra_plots,
            plot_dir,
            mask,
        )


if __name__ == "__main__":
    main()
