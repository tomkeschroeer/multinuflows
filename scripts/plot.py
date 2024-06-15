"""
Create a simple plot comparing the test set neutrino kinematics to truth
"""

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from pathlib import Path
import h5py
import numpy as np
from  numpy.lib.recfunctions import structured_to_unstructured as s2u
import vector
import torch as T
from puma import Histogram, HistogramPlot
import matplotlib.pyplot as plt

from src.datamodules.physics import Mom4Vec
from src.utils import read_dilepton_file
from utils import plot_n, draw_n



root = "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/"
# Paths to the relevant files
# data_files = [
#     "/home/users/s/schroeer/scratch/PhD/NuFlows/data/ttH_all_test.h5",
#     "/home/users/s/schroeer/scratch/PhD/NuFlows/data/ttH_all_test.h5",
#     # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_two_test.h5",
#     # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_three_test.h5",
#     # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_two_test.h5",
#     # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_three_test.h5",
#     # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_four_test.h5"
# ]
# model_files = [
#     "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus/outputs/ttH_all_test.h5",
#     "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus/outputs/ttH_all_test.h5",
#     # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_gen_new/nu2flows_models/outputs/ttH_two_test_combined.h5",
#     # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_gen_new/nu2flows_models/outputs/ttH_three_test_combined.h5",
#     # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_models/leptop/ttH_two_test.h5",
# ]
# model_dir = "nu2flows_models/all_nus/outputs/plots_hists"

#toms:
data_files = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410470_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407350_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410156_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312440_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410219_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410465_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407342_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/412043_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407356_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/346344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312441_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410558_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410646_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410220_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410408_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/304014_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410155_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407348_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410560_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410218_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/504346_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312442_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410482_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312446_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410157_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312445_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/410081_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/407343_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/346345_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312444_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom/312443_all_test.h5",
]

model_files = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410470_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407350_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410156_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312440_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410219_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410465_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407342_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/412043_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407356_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/346344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312441_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410558_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410646_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410220_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410408_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/304014_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410155_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407348_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410560_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410218_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/504346_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312442_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410482_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312446_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410157_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312445_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/410081_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/407343_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/346345_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312444_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms/outputs/312443_all_test.h5",
]
model_dir = "nu2flows_models/all_nus_toms/outputs/plots_hists"

var_bins = {
    "energy" : np.linspace(0, 600, 20),
    "px" : np.linspace(-300, 300, 20),#-300, 300, 20),
    "py" : np.linspace(-300, 300, 20),
    "pz" : np.linspace(-300, 300, 20),
    "W_mass": np.linspace(0, 200, 3), #20),
    "top_mass": np.linspace(0, 400, 3), #20),
}

class Plotter:
    def __init__(self, data_files, model_files):
        self.data_files = data_files
        self.model_files = model_files
        self.plot_dir = Path(f"{root}{model_dir}")
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.neutrino_truth_data = False 
        self.nutruths = None
        self.nuflows = None
        self.topmasses = None
        self.wmasses = None
        self.total_neutrino_n = 4

    def Run(self):
        self.nutruths, self.nuflows = self.get_truth_flows()
        self.topmasses, self.wmasses = self.get_top_w_masses()

    def plot_masses(self):
        for keys, dis in self.topmasses.items():
            for k,v in dis.items():
                plot_histo = HistogramPlot(
                        n_ratio_panels=0,
                        ylabel="Number of jets",
                        xlabel="mass $m$ [GeV]",
                        logy=False,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        underoverflow=True,
                        bins=var_bins["top_mass"],
                        norm=False,
                        y_scale=1.5,
                        atlas_second_tag="$\\sqrt{s}=13$ TeV,\n $t\\bar{t}$, $f_{c}=0.018$",
                    )

                n_decs = int(keys.split("_")[0])
                plot_histo.add(
                    Histogram(
                        v,
                        label=f"$t$ mass, {n_decs} lep. decays, top {k[-1]}",
                        colour="blue",

                        ratio_group="top",
                    )
                )

                plot_histo.draw()
                plot_histo.savefig(self.plot_dir / f"{keys}_{k}_top_truth.png" if self.neutrino_truth_data else self.plot_dir / f"{keys}_{k}_top_flow.png")

        for keys, dis in self.wmasses.items():
            for k,v in dis.items():
                plot_histo = HistogramPlot(
                        n_ratio_panels=0,
                        ylabel="Normalised number of jets",
                        xlabel="mass [GeV]",
                        logy=False,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        bins=var_bins["W_mass"],
                        y_scale=1.5,
                        norm=False,
                        atlas_second_tag="$\\sqrt{s}=13$ TeV, \n$t\\bar{t}$, $f_{c}=0.018$",
                    )

                n_decs = int(keys.split("_")[0])
                plot_histo.add(
                    Histogram(
                        v,
                        label=f"$W$ mass, {n_decs} lep. decays, $W$ {k[-1]}",
                        colour="red",
                        linestyle="-",
                        alpha=0.5,
                        # edgecolor="black"
                    )
                )

                plot_histo.draw()
                plot_histo.savefig(self.plot_dir / f"{keys}_{k}_w_truth.png" if self.neutrino_truth_data else self.plot_dir / f"{keys}_{k}_w_flow.png")
        
    def plot_neutrino_quantities(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                for q in [("energy", "Energy [MeV]"), ("px","$p_x$ [MeV]"), ("py","$p_y$ [MeV]"), ("pz","$p_z$ [MeV]")]:
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].energy
                    elif q[0] == "px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].px
                    elif q[0] == "py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].py
                    elif q[0] == "pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pz
                    # exit()
                    plot_histo = HistogramPlot(
                        n_ratio_panels=0,
                        ylabel="Normalised number of jets",
                        xlabel=q[1],
                        logy=False,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        bins=var_bins[q[0]],
                        y_scale=1.5,
                        norm=False,
                        underoverflow=True,
                        atlas_second_tag="$\\sqrt{s}=13$ TeV, \n$\\bar{t}t$, $f_{c}=0.018$",
                    )
                    h = Histogram(
                            neutr_truth,
                            label="$\\nu$ truth",
                            # colour="red",
                            ratio_group=q[0],
                            colour="grey",
                            alpha=0.5,
                            histtype="stepfilled", 
                            linestyle="-"
                        )
                    plot_histo.add(
                        h,
                        reference = True,
                    )
                    for fl in range(neutr_flow.shape[-1]):
                        plot_histo.add(
                            Histogram(
                                neutr_flow[:,fl],
                                label="$\\nu$-flow",
                                colour="blue",
                                ratio_group=q[0],
                                linewidth=0.5,
                            ),
                            key=f"flow_{fl}"
                        )
                    # Add the histograms
                    
                    # plot_histo.add(
                    #     Histogram(
                    #         neutr_flow,
                    #         label="$\\nu$-flow",
                    #         colour="blue",
                    #         ratio_group=q[0],
                    #         linewidth=0.5
                    #     ),
                    # )

                    draw_n(plot_histo)
                    plot_histo.savefig(self.plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}.png", transparent=False)

    def plot_neutrino_quantities_per_event(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                for q in [("energy", "Energy [MeV]"), ("px","$p_x$ [MeV]"), ("py","$p_y$ [MeV]"), ("pz","$p_z$ [MeV]")]:
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].energy
                    elif q[0] == "px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].px
                    elif q[0] == "py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].py
                    elif q[0] == "pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pz
                    plot_dir = Path(f"{self.plot_dir}/events_{i}_neutrinos_neutr_{j}")
                    plot_dir.mkdir(parents=True, exist_ok=True)
                    for k in range(len(neutr_truth)):
                        
                        plot_histo = HistogramPlot(
                            n_ratio_panels=0,
                            ylabel="Normalised number of jets",
                            xlabel=q[1],
                            logy=False,
                            leg_ncol=1,
                            figsize=(5.5, 4.5),
                            bins=var_bins[q[0]],
                            y_scale=1.5,
                            norm=True,
                            underoverflow=True,
                            atlas_second_tag="$\\sqrt{s}=13$ TeV, \n$\\bar{t}t$, $f_{c}=0.018$",
                        )

                        # plot_histo.add(
                        #     Histogram(
                        #         np.reple(neutr_truth[i]),
                        #         label="$\\nu$ truth",
                        #         # colour="red",
                        #         ratio_group=q[0],
                        #         colour="grey",
                        #         alpha=0.5,
                        #         histtype="stepfilled", 
                        #         linestyle="-",
                        #     ),
                        #     reference = True,
                        # )
                        # plot_histo.axis_top.add_line(plt.Line2D([neutr_truth[k], neutr_truth[k]], [0,1], color="blue", linewidth=0.5))
                        plot_histo.draw_vlines(xs=[neutr_truth[k]], labels=["$\\nu$-Truth"])
                        plot_histo.add(
                            Histogram(
                                neutr_flow[k,:],
                                label="$\\nu$-flow",
                                colour="blue",
                                ratio_group=q[0],
                                linewidth=0.5,
                            )
                        )
                        plot_histo.draw()
                        plot_histo.savefig(plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}_event_{k}.png", transparent=False)
    
    def plot_neutrino_quantities_2D(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                for q in [("energy", "Energy [MeV]"), ("px","$p_x$ [MeV]"), ("py","$p_y$ [MeV]"), ("pz","$p_z$ [MeV]")]:
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].energy
                    elif q[0] == "px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].px
                    elif q[0] == "py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].py
                    elif q[0] == "pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pz

                    # Initialise the figure
                    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
                    hist = ax.hist2d(
                        neutr_flow.flatten(),
                        np.repeat(neutr_truth, len(neutr_flow[0]), axis=-1).flatten(),
                        bins=var_bins[q[0]],
                        # weights=weights,
                        cmap="coolwarm",
                        norm="log"
                    )
                    # if equal_aspect:
                    #     ax.set_aspect("equal")

                    # Add line
                    # if incl_line:
                    #     ax.plot([min(hist[1]), max(hist[1])], [min(hist[2]), max(hist[2])], "k--", lw=1)

                    # Add colourbar
                    # if incl_cbar:
                    #     divider = make_axes_locatable(ax)
                    #     cax = divider.append_axes("right", size="5%", pad=0.05)
                    #     try:  # Hacky solution to fix this sometimes failing if the values are shit
                    #         fig.colorbar(hist[3], cax=cax, orientation="vertical", label="frequency")
                    #     except Exception:
                    #         pass

                    # Axis labels and titles
                    ax.set_xlabel(f"$\\nu$ flows {q[1]}")
                    ax.set_ylabel(f"$\\nu$ truth {q[1]}")

                    # Correlation coeficient
                    # if do_pearson:
                    #     ax.text(
                    #         0.05,
                    #         0.92,
                    #         f"r = {pearsonr(x_vals, y_vals)[0]:.3f}",
                    #         transform=ax.transAxes,
                    #         fontsize="large",
                    #         bbox=dict(facecolor="white", edgecolor="black"),
                    #     )

                    # Save the image
                    fig.tight_layout()
                    fig.savefig(f"{self.plot_dir}/2D_plot_{q[0]}_n_neutr_{i}_n{j}")

                    plt.close(fig)
        
    def get_truth_flows(self):
        nuflows = {}
        nutruths = {}
        for i in range(self.total_neutrino_n):
            nuflows[f"nuflows_{i}"] = {
                    "name": "nu2flows",
                    "label": r"$\nu^2$-Flows",
                    "hist_kwargs": {"color": "b"},
                }
            nutruths[f"nutruth_{i}"]= {
                    "name": "truth_nu",
                    "label": r"$\nu$-Truth",
                    "hist_kwargs": {"color": "grey", "fill": True, "alpha": 0.5},
                    "err_kwargs": {"color": "grey", "hatch": "///"},
                }
            for j in range(i+1):
                nuflows[f"nuflows_{i}"][f"nu_{j}"] = {}
                nutruths[f"nutruth_{i}"][f"nu_{j}"] = {}

        # Combine the two neutrino types into a single list
        for data_file, model_file in zip(self.data_files, self.model_files):
            data_file = h5py.File(data_file, "r")
            model_file = h5py.File(model_file, "r")
            mask_data = (data_file["delphes"]["neutrinos"]["pt"] != 0)
            for k in model_file.keys():
                if "log" in k: continue
                n, i = self.get_n_i(k)
                mask_data_n = (mask_data.sum(axis=-1) == n+1)
                if len(nutruths[f"nutruth_{n}"][f"nu_{i}"]) == 0:
                    pt = data_file["delphes"]["neutrinos"]["pt"][mask_data_n][..., i]/1e3
                    nutruths[f"nutruth_{n}"][f"nu_{i}"] = {
                            "pt": pt,
                            "eta": data_file["delphes"]["neutrinos"]["eta"][mask_data_n][..., i],
                            "phi": data_file["delphes"]["neutrinos"]["phi"][mask_data_n][..., i],
                        }
                    px =  model_file[f"n_neutrinos_{n}_neutrino_{i}"][..., 0]/1e3
                    nuflows[f"nuflows_{n}"][f"nu_{i}"] ={
                            "px": px,
                            "py": model_file[f"n_neutrinos_{n}_neutrino_{i}"][..., 1]/1e3,
                            "pz": model_file[f"n_neutrinos_{n}_neutrino_{i}"][..., 2]/1e3,
                        }
                else:
                    for key in nutruths[f"nutruth_{n}"][f"nu_{i}"].keys():
                        if key == "pt":
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][..., i]/1e3), axis=-1)
                        else:
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][..., i]), axis=-1)
                    for num, key in enumerate(nuflows[f"nuflows_{n}"][f"nu_{i}"].keys()):
                        nuflows[f"nuflows_{n}"][f"nu_{i}"][key] = np.concatenate((nuflows[f"nuflows_{n}"][f"nu_{i}"][key], model_file[f"n_neutrinos_{n}_neutrino_{i}"][..., num]/1e3), axis=-2)
            model_file.close()
            data_file.close()
        for k in nutruths.keys():
            n_neutr = k.split("_")[-1]
            for i in range(int(n_neutr)+1):
                if len(nutruths[k][f"nu_{i}"]) == 0:
                    continue
                nutruths[k][f"nu_{i}"]["mass"]= np.zeros_like(nutruths[k][f"nu_{i}"]["pt"])
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["mass"] = np.zeros_like(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["px"])
                nutruths[k][f"nu_{i}"] = vector.array(nutruths[k][f"nu_{i}"])
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"] = vector.array(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"])
        return nutruths, nuflows

    def get_n_i(self, key):
        n = int(key.split("_")[2])
        i = int(key.split("_")[-1])
        return n, i

    def get_mask_topind(self, data):
        leps, jets_m ,jets, jets_tagged = data
        mask = []
        for i in range(leps.shape[0]):
            m = (jets == leps[i])
            if leps[i] == 0:
                m[~jets_m] = False
            if np.sum(m) > 1:
                m = np.logical_and(m, jets_tagged)
            if np.sum(m) > 1:
                m = np.zeros_like(m)
            mask.append(m)
        return mask

    def get_top_w_masses(self):
        topmasses, wmasses = {}, {}
        n_neutrr = 4
        for n in range(n_neutrr):
            topmasses[f"{n+1}_lep_decays"] = {}
            wmasses[f"{n+1}_lep_decays"] = {}
        neutrino_truth_data = False
        for data_file, model_file in zip(self.data_files,self.model_files):
            with h5py.File(data_file, "r") as d_file:
                # nneutri = d_file["delphes"]["leptons"].shape[1]
                leps = vector.array({n: d_file["delphes"]["leptons"][n] for n in d_file["delphes"]["leptons"].dtype.names})
                jets = vector.array({n: d_file["delphes"]["jets"][n] for n in d_file["delphes"]["jets"].dtype.names})
                if neutrino_truth_data:
                    neutrino_dict = {n: d_file["delphes"]["neutrinos"][n] for n in d_file["delphes"]["neutrinos"].dtype.names}
                    neutrino_dict["mass"] = np.zeros_like(neutrino_dict["pt"])
                    neutrinos = vector.array(neutrino_dict)
                nneutri = max(np.sum(leps.px != 0, axis=-1))
            data = [[a, m.flatten(), b, t] for a, m, b, t in zip(leps["TopIndex"], jets.px != 0., jets["TopIndex"], jets["is_tagged"])]
            jet_masks = np.array(list(map(self.get_mask_topind, data)))
            lepton_masks = np.any(jet_masks, axis = -1)
            for i in range(nneutri):
                with h5py.File(model_file,"r") as m_file:
                    shape = m_file[f"n_neutrinos_{nneutri-1}_neutrino_{i}"].shape
                    if not neutrino_truth_data:
                        neutrinos = vector.array({
                            "px": np.mean(m_file[f"n_neutrinos_{nneutri-1}_neutrino_{i}"][..., 0], axis=-1)/1e3,
                            "py": np.mean(m_file[f"n_neutrinos_{nneutri-1}_neutrino_{i}"][..., 1], axis=-1)/1e3,
                            "pz": np.mean(m_file[f"n_neutrinos_{nneutri-1}_neutrino_{i}"][..., 2], axis=-1)/1e3,
                            "mass": np.zeros(shape=(shape[0]))
                        })

                    leps_px =  leps.px[:, i][lepton_masks[:,i]]/1e3
                    leps_py = leps.py[:, i][lepton_masks[:,i]]/1e3
                    leps_pz = leps.pz[:, i][lepton_masks[:,i]]/1e3
                    leps_energy = leps.energy[:, i][lepton_masks[:,i]]/1e3
                    leps_m = leps.mass[:, i][lepton_masks[:,i]]/1e3

                    jets_px = jets.px[jet_masks[:, i]]/1e3
                    jets_py = jets.py[jet_masks[:, i]]/1e3
                    jets_pz = jets.pz[jet_masks[:, i]]/1e3
                    jets_energy = jets.energy[jet_masks[:, i]]/1e3
                    jets_m = jets.mass[jet_masks[:, i]]/1e3

                    if neutrino_truth_data:
                        neutrino_px = neutrinos.px[:, i][lepton_masks[:,i]]
                        neutrino_py = neutrinos.py[:, i][lepton_masks[:,i]]
                        neutrino_pz = neutrinos.pz[:, i][lepton_masks[:,i]]
                        neutrino_energy = neutrinos.energy[:, i][lepton_masks[:,i]]
                    else:
                        neutrino_px = neutrinos.px[lepton_masks[:,i]]
                        neutrino_py = neutrinos.py[lepton_masks[:,i]]
                        neutrino_pz = neutrinos.pz[lepton_masks[:,i]]
                        neutrino_energy = neutrinos.energy[lepton_masks[:,i]]

                    px_top = jets_px + leps_px + neutrino_px
                    py_top = jets_py + leps_py + neutrino_py
                    pz_top = jets_pz + leps_pz + neutrino_pz
                    enery_top = jets_energy + leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

                    px_w = leps_px + neutrino_px
                    py_w = leps_py + neutrino_py
                    pz_w = leps_pz + neutrino_pz
                    energy_w = leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

                    topmasses[f"{nneutri}_lep_decays"][f"top_{i}"] = (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5
                    wmasses[f"{nneutri}_lep_decays"][f"w_{i}"] = (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5
        return topmasses, wmasses

if __name__ == "__main__":
    plotter = Plotter(data_files, model_files)
    plotter.Run()
    plotter.plot_masses()
    plotter.plot_neutrino_quantities()
    # plotter.plot_neutrino_quantities_per_event()
    # plotter.plot_neutrino_quantities_2D()

# Create the plotting folder

# print(nutruths.toDict())
# print(nuflows.toDict())

# for i in range(total_neutrino_n):
#     for j in range(i+1):
#         if len(nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
#             continue
#         neutrino_pair = [nutruths[f"nutruth_{i}"], nuflows[f"nuflows_{i}"]]
#         neutrino_truth = Mom4Vec(nutruths[f"nutruth_{i}"][f"nu_{j}"])
#         neutrino_flow = Mom4Vec(nuflows[f"nuflows_{i}"][f"nu_{j}"])
#         neutrinos = [neutrino_truth, neutrino_flow]
#         print(f"i = {i}, j = {j}")
#         print(f"lngth ntruth = {len(neutrino_truth)}, length nflow = {len(neutrino_flow)}")
#         plot_multi_hists_2(
#             data_list=[n.E for n in neutrinos],
#             data_labels=[n.label for n in neutrino_pair],
#             col_labels="Energy [GeV]",
#             path=plot_dir / f"energy_nneutr_{i+1}_n{j+1}.png",
#             # bins=np.linspace(0, 1_000_000, 100),
#             do_err=True,
#             hist_kwargs=[n.hist_kwargs for n in neutrino_pair],
#             err_kwargs=[n.err_kwargs for n in neutrino_pair],
#         )
#         plot_multi_hists_2(
#             data_list=[n.px for n in neutrinos],
#             data_labels=[n.label for n in neutrino_pair],
#             col_labels="$p_x$ [GeV]",
#             path=plot_dir / f"px_nneutr_{i+1}_n{j+1}.png",
#             # bins=np.linspace(0, 1_000_000, 100),
#             do_err=True,
#             hist_kwargs=[n.hist_kwargs for n in neutrino_pair],
#             err_kwargs=[n.err_kwargs for n in neutrino_pair],
#         )
#         plot_multi_hists_2(
#             data_list=[n.py for n in neutrinos],
#             data_labels=[n.label for n in neutrino_pair],
#             col_labels="$p_y$ [GeV]",
#             path=plot_dir / f"py_nneutr_{i+1}_n{j+1}.png",
#             # bins=np.linspace(0, 1_000_000, 100),
#             do_err=True,
#             hist_kwargs=[n.hist_kwargs for n in neutrino_pair],
#             err_kwargs=[n.err_kwargs for n in neutrino_pair],
#         )
#         plot_multi_hists_2(
#             data_list=[n.pz for n in neutrinos],
#             data_labels=[n.label for n in neutrino_pair],
#             col_labels="$p_z$ [GeV]",
#             path=plot_dir / f"pz_nneutr_{i+1}_n{j+1}.png",
#             # bins=np.linspace(0, 1_000_000, 100),
#             do_err=True,
#             hist_kwargs=[n.hist_kwargs for n in neutrino_pair],
#             err_kwargs=[n.err_kwargs for n in neutrino_pair],
#         )