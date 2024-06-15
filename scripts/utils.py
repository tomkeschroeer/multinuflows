from puma.utils import get_good_colours, logger 
from puma.utils.histogram import hist_w_unc
import numpy as np
import matplotlib as mpl
from copy import deepcopy

def plot_n(histo, **kwargs):
    """Plotting curves. This also generates the bins of the histograms that are
    added to the plot. Plot objects are drawn in the same order as they were added
    to the plot.

    Parameters
    ----------
    **kwargs: kwargs
        Keyword arguments passed to matplotlib.axes.Axes.hist()

    Returns
    -------
    Line2D
        matplotlib Line2D object

    Raises
    ------
    ValueError
        If specified bins type is not supported.
    """
    if histo.ylabel is not None and histo.norm and "norm" not in histo.ylabel.lower():
        logger.warning(
            "You are plotting normalised distributions but 'norm' is not "
            "included in your y-label."
        )
    plt_handles = []

    # Calculate bins of stacked histograms to ensure all histograms fit in plot
    if isinstance(histo.bins, (np.ndarray, list)):
        logger.debug("Using bin edges defined in plot instance.")
        if histo.bins_range is not None:
            logger.warning(
                "You defined a range for the histogram, but also an array with "
                "the bin edges. The range will be ignored."
            )
    elif isinstance(histo.bins, int):
        logger.debug("Calculating bin edges of %i equal-width bins", histo.bins)
        _, histo.bins = np.histogram(
            np.hstack([elem.values for elem in histo.plot_objects.values()]),  # noqa: PD011
            bins=histo.bins,
            range=histo.bins_range,
        )
    else:
        raise TypeError("Unsupported type for bins. Supported types: int, numpy.array, list")

    # Loop over all plot objects and plot them
    bins = histo.bins

    # Stacked dict for the stacked histogram
    histo.stacked_dict = {
        "x": [],
        "weights": [],
        "color": [],
        "band": None,
        "unc": None,
    }

    hists = []
    hists_unc = []
    hists_band = []
    edges = None
    add_order_after = deepcopy(histo.add_order)
    for key in histo.add_order:
        if "flow" in str(key):
            elem = histo.plot_objects[key]
            elem.bin_edges, elem.hist, elem.unc, elem.band = hist_w_unc(
                elem.values,
                weights=elem.weights,
                bins=histo.bins,
                bins_range=histo.bins_range,
                normed=histo.norm,
                underoverflow=histo.underoverflow,
            )

            if edges is not None:
                assert np.array_equal(edges, elem.bin_edges)
            edges = elem.bin_edges
            hists.append(elem.hist)
            hists_unc.append(elem.unc)
            hists_band.append(elem.band)
            add_order_after.remove(key)
            del histo.plot_objects[key]
    sum_hist  = 1 / np.mean(1 / np.array(hists), axis=0)
    hist_err = np.sqrt(1 / np.sum(1 / np.array(hists), axis=0))
    band = sum_hist - hist_err
    elem.hist = sum_hist
    elem.unc = hist_err
    elem.band = band
    histo.plot_objects["sum_flow"] = elem
    
    histo.add_order = add_order_after
    histo.add_order.append("sum_flow")

        # MAYBE CHECK HERE THAT histo.bins and elem.bin_edges are
        # equivalent for plotting or throw error!
    for key in histo.add_order:
        elem = histo.plot_objects[key]
        if key != "sum_flow":
            elem.bin_edges, elem.hist, elem.unc, elem.band = hist_w_unc(
                elem.values,
                weights=elem.weights,
                bins=histo.bins,
                bins_range=histo.bins_range,
                normed=histo.norm,
                underoverflow=histo.underoverflow,
            )
        if histo.discrete_vals is not None:
            # bins are recalculated for the discrete values
            bins = histo.get_discrete_values(elem)

        # Check if the histogram is data
        if elem.is_data is True:
            # Plot data
            histo.axis_top.errorbar(
                x=(bins[:-1] + bins[1:]) / 2,
                y=elem.hist,
                yerr=elem.unc if histo.draw_errors else 0,
                color=elem.colour,
                label=elem.label,
                alpha=elem.alpha,
                linewidth=elem.linewidth,
                linestyle=elem.linestyle,
                marker=elem.marker,
                markersize=elem.markersize,
            )

            plt_handles.append(
                mpl.lines.Line2D(
                    [],
                    [],
                    color=elem.colour,
                    label=elem.label,
                    alpha=elem.alpha,
                    linewidth=elem.linewidth,
                    linestyle=elem.linestyle,
                    marker=elem.marker,
                )
            )

        elif histo.stacked:
            histo.stacked_dict["x"].append(bins[:-1])
            histo.stacked_dict["weights"].append(elem.hist)
            histo.stacked_dict["color"].append(elem.colour)

            if histo.stacked_dict["band"] is None:
                histo.stacked_dict["band"] = elem.band

            else:
                histo.stacked_dict["band"] += elem.band

            if histo.stacked_dict["unc"] is None:
                histo.stacked_dict["unc"] = elem.unc

            else:
                histo.stacked_dict["unc"] += elem.unc

            # Add the element to the legend with a "bar"
            plt_handles.append(
                mpl.patches.Patch(
                    color=elem.colour,
                    label=elem.label,
                    alpha=elem.alpha,
                )
            )

        else:
            # Plot histogram
            histo.axis_top.hist(
                x=bins[:-1],
                bins=bins,
                weights=elem.hist,
                histtype=elem.histtype,
                color=elem.colour,
                label=elem.label,
                alpha=elem.alpha,
                linewidth=elem.linewidth,
                linestyle=elem.linestyle,
                **kwargs,
            )

            # Plot histogram uncertainty
            if histo.draw_errors:
                bottom_error = np.array([elem.band[0], *elem.band.tolist()])
                top_error = elem.band + 2 * elem.unc
                top_error = np.array([top_error[0], *top_error.tolist()])
                histo.axis_top.fill_between(
                    x=elem.bin_edges,
                    y1=bottom_error,
                    y2=top_error,
                    color=elem.colour,
                    alpha=0.3,
                    zorder=1,
                    step="pre",
                    edgecolor="none",
                )

            # Add standard "Line" to legend
            plt_handles.append(
                mpl.lines.Line2D(
                    [],
                    [],
                    color=elem.colour,
                    label=elem.label,
                    alpha=elem.alpha,
                    linewidth=elem.linewidth,
                    linestyle=elem.linestyle,
                    marker=elem.marker,
                )
            )

    if histo.stacked:
        histo.axis_top.hist(
            x=histo.stacked_dict["x"],
            bins=bins,
            weights=histo.stacked_dict["weights"],
            color=histo.stacked_dict["color"],
            histtype=histo.histtype,
            alpha=elem.alpha,
            linewidth=elem.linewidth,
            linestyle=elem.linestyle,
            stacked=histo.stacked,
            **kwargs,
        )

    # Check if errors should be drawn
    # If stacked is true, plot the combined uncertainty
    if histo.draw_errors and histo.stacked:
        bottom_error = histo.stacked_dict["band"]
        bottom_error = np.array([bottom_error[0], *bottom_error.tolist()])
        top_error = histo.stacked_dict["band"] + 2 * histo.stacked_dict["unc"]
        top_error = np.array([top_error[0], *top_error.tolist()])
        histo.axis_top.fill_between(
            x=elem.bin_edges,
            y1=bottom_error,
            y2=top_error,
            color=elem.colour,
            alpha=0.3,
            zorder=1,
            step="pre",
            edgecolor="none",
        )

    if histo.discrete_vals is not None:
        histo.bins = bins

    histo.plotting_done = True
    return plt_handles

def draw_n(plot_histo, labelpad: int | None = None):
    """Draw figure.

    Parameters
    ----------
    labelpad : int, optional
        Spacing in points from the axes bounding box including
        ticks and tick labels, by default "ratio"

    """
    plt_handles = plot_n(plot_histo)

    if plot_histo.n_ratio_panels > 0:
        plot_histo.plot_ratios()

    plot_histo.set_xlim(
        plot_histo.bins[0] if plot_histo.xmin is None else plot_histo.xmin,
        plot_histo.bins[-1] if plot_histo.xmax is None else plot_histo.xmax,
    )
    plot_histo.set_log()
    plot_histo.set_y_lim()
    plot_histo.set_xlabel()
    plot_histo.set_tick_params()
    plot_histo.set_ylabel(plot_histo.axis_top)

    if plot_histo.n_ratio_panels > 0:
        plot_histo.set_ylabel(
            plot_histo.ratio_axes[0],
            plot_histo.ylabel_ratio[0],
            align_right=False,
            labelpad=labelpad,
        )

    if plot_histo.bin_width_in_ylabel is True:
        plot_histo.add_bin_width_to_ylabel()

    legend_axis = plot_histo.axis_top

    plot_histo.make_legend(plt_handles, ax_mpl=legend_axis)
    plot_histo.set_title()

    if plot_histo.apply_atlas_style:
        plot_histo.atlasify()