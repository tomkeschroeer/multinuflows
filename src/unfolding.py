import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyunfold import iterative_unfold

from mattstools.mattstools.plotting import truncate_colormap
from mattstools.mattstools.utils import signed_angle_diff
from src.datamodules.physics import Mom4Vec


def get_yrange_ticks(inner_bins, outer_bins):
    Nout = len(outer_bins) - 1
    Nin = len(inner_bins) - 1
    values = np.arange(Nout * Nin) + 0.5

    in_ticks = [rf"$<${inner_bins[1]}"]
    for i in range(1, len(inner_bins) - 2):
        in_ticks.append(rf"{inner_bins[i]}$-${inner_bins[i+1]}")
    in_ticks.append(rf"$\geq${inner_bins[-2]}")
    in_ticks = in_ticks * (len(outer_bins) - 1)
    return values, in_ticks


def get_interval_ticks(inner_bins, outer_bins, pre_str, post_str):
    Nout = len(outer_bins) - 1
    Nin = len(inner_bins) - 1
    values = Nin * np.arange(1, Nout + 1) - Nin / 2 - 0.5

    ticks = []

    if Nout == 1:
        return get_yrange_ticks(inner_bins, outer_bins)

    # First tick gets a smaller than
    ticks.append(f"{pre_str} $<$ {outer_bins[1]} {post_str}")

    # Others get the range
    for i in range(1, Nout - 1):
        ticks.append(
            rf"{outer_bins[i]} $\leq$ {pre_str} $<$ {outer_bins[i+1]} {post_str}"
        )

    # Final gets the greater than
    if Nout > 1:
        ticks.append(rf"{pre_str} $\geq$ {outer_bins[-2]} {post_str}")

    return values, ticks


def two_level_unfolding_matrix(
    nu, file_data, inner_var, outer_bins, inner_bins, plot_dir
) -> None:
    # Get the outer variable which for now is always m_ttbar
    rec_outer = nu.ttbar.m
    tru_top = Mom4Vec(
        file_data.truth_particles[:, 0, 1:],
        is_cartesian=False,
        final_is_mass=True,
    )
    tru_antitop = Mom4Vec(
        file_data.truth_particles[:, 5, 1:],
        is_cartesian=False,
        final_is_mass=True,
    )
    tru_top.to_cartesian()
    tru_antitop.to_cartesian()
    tru_ttbar = tru_top + tru_antitop
    tru_outer = tru_ttbar.m

    # Set the inner var as the rapidity of the ttbar system
    if inner_var == "ttbar_rapidity":
        inner_label = r"ttbar rapidity"
        rec_inner = nu.ttbar.rapidity
        tru_inner = tru_ttbar.rapidity

    # Set the inner var as the pt of the ttbar system
    elif inner_var == "ttbar_pt":
        inner_label = r"ttbar $p_\mathrm{T}$ [GeV]"
        rec_inner = nu.ttbar.pt
        tru_inner = tru_ttbar.pt
        from mattstools.mattstools.plotting import plot_multi_hists_2

        plot_multi_hists_2(rec_inner, "truth", "pt", "here.png")

    # Set the inner variable as the pt of the top quark
    elif inner_var == "top_pt":
        inner_label = r"top $p_\mathrm{T}$ [GeV]"
        rec_inner = nu.top.pt
        tru_inner = tru_top.pt

    # Set the inner var as the phi seperation of the leptons
    elif inner_var == "lep_delphi":
        inner_label = r"$\Delta \phi(\ell^{+}, \ell^{-}) / \pi$ [rad/$\pi$]"
        tru_lep = Mom4Vec(
            file_data.truth_particles[:, 3, 1:],
            is_cartesian=False,
            final_is_mass=True,
        )
        tru_antilep = Mom4Vec(
            file_data.truth_particles[:, 8, 1:],
            is_cartesian=False,
            final_is_mass=True,
        )
        rec_inner = (
            np.abs(
                signed_angle_diff(
                    file_data.leptons[:, 0].phi, file_data.leptons[:, 1].phi
                )
            )
            / np.pi
        )
        rec_inner = np.repeat(np.expand_dims(rec_inner, 1), rec_outer.shape[1], axis=1)
        tru_inner = np.abs(signed_angle_diff(tru_lep.phi, tru_antilep.phi)) / np.pi

    else:
        raise ValueError("Unrecognised inner variable: ", inner_var)

    # Duplicate the truth variables across the nu dimension and flatten
    tru_outer = np.repeat(np.expand_dims(tru_outer, 1), rec_outer.shape[1], axis=1)
    tru_inner = np.repeat(np.expand_dims(tru_inner, 1), rec_inner.shape[1], axis=1)
    rec_outer = rec_outer.flatten()
    tru_outer = tru_outer.flatten()
    rec_inner = rec_inner.flatten()
    tru_inner = tru_inner.flatten()

    # Define the bins
    Nout = len(outer_bins) - 1
    Nin = len(inner_bins) - 1

    # Fill in the total histogram
    total_hist = np.zeros((Nout * Nin, Nout * Nin))
    for row in range(Nout):
        for col in range(Nout):
            rec_mask = (outer_bins[col] < rec_outer) & (rec_outer < outer_bins[col + 1])
            tru_mask = (outer_bins[row] < tru_outer) & (tru_outer < outer_bins[row + 1])
            mask = rec_mask & tru_mask
            rec_data = rec_inner[mask]
            tru_data = tru_inner[mask]
            hist = np.histogram2d(tru_data, rec_data, bins=[inner_bins, inner_bins])[0]
            total_hist[row * Nin : (row + 1) * Nin, col * Nin : (col + 1) * Nin] = hist

    # Define all the variants of the histogram needed for the unfolding
    data_hist = np.sum(total_hist, axis=-2) / nu.nu.shape[1]
    tru_hist = np.sum(total_hist, axis=-1) / nu.nu.shape[1]
    data_err = np.sqrt(data_hist)
    total_hist_err = np.sqrt(total_hist)

    # Scale the total histogram and its error such that each truth row sums to 1
    scale = total_hist.sum(axis=-1, keepdims=1)
    total_hist /= scale
    total_hist_err /= scale

    # Create a percentage histogram used for plotting, also make the 0's not be plotted
    total_hist_per = np.rint(100 * total_hist)
    total_hist_per[total_hist_per == 0] = np.nan

    # Create the image and the imshow
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    imshw = ax.imshow(
        total_hist_per,
        origin="lower",
        vmin=0,
        vmax=100,
        cmap=truncate_colormap("Blues", minval=0, maxval=0.6),
        extent=(0, Nout * Nin, 0, Nout * Nin),
    )

    # Iterate through each pixel and add the value text
    for i in range(Nout * Nin):
        for j in range(Nout * Nin):
            val = total_hist_per.T[i, j]
            if val and not np.isnan(val):
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    int(val),
                    color="k",
                    ha="center",
                    va="center",
                    fontweight="bold",
                )

    # Grid lines for the outer bins
    ax.hlines(Nin * np.arange(Nout), 0, Nout * Nin, color="k", linestyle="--")
    ax.vlines(Nin * np.arange(Nout), 0, Nout * Nin, color="k", linestyle="--")

    # Labels, note the large size
    ax.set_xlabel("Detector-level " + inner_label, fontsize=20)
    ax.set_ylabel("Parton-level " + inner_label, fontsize=20)

    # Add the colorbar to the axes
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(imshw, cax=cax, orientation="vertical")
    cbar.set_label("Migration [%]", size=20)

    # All the changes to the tick setup!
    ax.tick_params(which="minor", direction="in", length=10, reset=True)
    ax.tick_params(which="major", length=0)
    ax.set_xticks(
        *get_interval_ticks(inner_bins, outer_bins, r"$m_{{t\bar{{t}}}}$", "GeV"),
        rotation=-20,
        ha="left",
        va="top",
    )
    ax.set_yticks(
        *get_yrange_ticks(inner_bins, outer_bins),
        ha="right",
    )
    ax.set_xticks(np.arange(Nout * Nin), minor=True)
    ax.set_xticks(np.arange(Nout * Nin), minor=True)

    # Final format and save
    sum_hist = np.nan_to_num(total_hist).T
    diag_score = np.trace(sum_hist) / np.sum(sum_hist)
    ax.set_title(nu.label, size=20, loc="left")
    ax.set_title(f"trace fraction = {diag_score:.2f}", size=15, loc="right")
    fig.tight_layout()
    plt.savefig(plot_dir / f"unfold_{inner_var}_{nu.name}.pdf")
    plt.close()

    # Here we perform the iterative unfolding
    unfolded_results = iterative_unfold(
        data=data_hist,
        data_err=data_err,
        response=total_hist.T,
        response_err=total_hist_err.T,
        efficiencies=np.ones_like(data_hist),
        efficiencies_err=np.ones_like(data_hist) * 0.01,
        # ts_stopping=0,
        ts="chi2",
        max_iter=2000,
    )

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x = np.arange(len(data_hist))
    ax.stairs(data_hist, label="Reconstructed")
    ax.stairs(tru_hist, label="Parton")
    ax.errorbar(
        x + 0.5,
        unfolded_results["unfolded"],
        yerr=np.sqrt(
            unfolded_results["stat_err"] ** 2 + unfolded_results["sys_err"] ** 2
        ),
        ls="None",
        marker=".",
        label="Unfolded",
    )

    # Major ticks have the bin labels
    ax.tick_params(which="major", length=0)
    ax.set_xticks(
        x + 0.5,
        list(map(chr, range(65, 65 + len(data_hist)))),
    )

    # Minor ticks have the markers
    ax.tick_params(which="minor", direction="out", length=10)
    ax.set_xticks(np.arange(len(data_hist) + 1), minor=True)

    ax.set_ylabel("Counts")
    ax.set_xlabel("Bin Index")
    ax.set_ylim(bottom=0)
    ax.legend(loc=1)
    fig.tight_layout()
    fig.savefig(
        plot_dir
        / f"unfold_closure_test_{len(outer_bins)}_{len(inner_bins)}_{inner_var}_{nu.name}.pdf"
    )
    plt.close()

    return unfolded_results


def plot_unfolding_errors(neutrino_list, key, plot_dir):
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    tru_err = np.sqrt(
        neutrino_list[0][key]["stat_err"] ** 2 + neutrino_list[0][key]["sys_err"] ** 2
    )
    tru_err_rat = tru_err / neutrino_list[0][key]["unfolded"]
    for nu in neutrino_list:
        err = np.sqrt(nu[key]["stat_err"] ** 2 + nu[key]["sys_err"] ** 2)
        err_rat = err / nu[key]["unfolded"]
        ax.stairs(err_rat / tru_err_rat, label=nu.label, **nu.hist_kwargs)

    # Major ticks have the bin labels
    ax.tick_params(which="major", length=0)
    ax.set_xticks(
        np.arange(len(err)) + 0.5,
        list(map(chr, range(65, 65 + len(err)))),
    )

    # Minor ticks have the markers
    ax.tick_params(which="minor", direction="out", length=10)
    ax.set_xticks(np.arange(len(err) + 1), minor=True)

    ax.set_ylabel("Relative Uncertainty Compared to Truth")
    ax.set_xlabel("Bin Index")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / f"unfold_error_{key}.pdf")
    plt.close()
