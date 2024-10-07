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

from src.datamodules.physics import Mom4Vec
from src.utils import read_dilepton_file
from utils import plot_n, draw_n

root = "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/"
# Paths to the relevant files
data_files = [
    "/home/users/s/schroeer/scratch/PhD/NuFlows/data/ttH_all_test.h5",
    "/home/users/s/schroeer/scratch/PhD/NuFlows/data/ttH_all_test.h5",
    # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_two_test.h5",
    # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_three_test.h5",
    # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_two_test.h5",
    # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_three_test.h5",
    # "/home/users/s/schroeer/scratch/PhD/NuFlows/data/leptop/ttH_four_test.h5"
]
model_files = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus/outputs/ttH_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus/outputs/ttH_all_test.h5",
    # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_gen_new/nu2flows_models/outputs/ttH_two_test_combined.h5",
    # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_gen_new/nu2flows_models/outputs/ttH_three_test_combined.h5",
    # "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_models/leptop/ttH_two_test.h5",
]

var_bins = {
    "energy" : np.linspace(0, 600, 20),
    "px" : np.linspace(-300, 300, 20),
    "py" : np.linspace(-300, 300, 20),
    "pz" : np.linspace(-300, 300, 20),
    "W_mass": np.linspace(0, 200, 3), #20),
    "top_mass": np.linspace(0, 400, 3), #20),
}

class Plotter:
    def __init__(self, data_files, model_files):
        self.data_files = data_files
        self.model_files = model_files
        self.plot_dir = Path(f"{root}nu2flows_models/all_nus/outputs/plots")
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.neutrino_truth_data = False 
        self.nutruths = None
        self.nuflows = None
        self.masks = {}
        self.topmasses = None
        self.wmasses = None
        self.n_leps = None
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
                        linewidth=0.5,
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
                    plot_histo.add(
                        Histogram(
                            neutr_truth,
                            label="$\\nu$ truth",
                            # colour="red",
                            ratio_group=q[0],
                            colour="grey",
                            alpha=0.5,
                            histtype="stepfilled", 
                            linestyle="-"
                        ),
                        reference = True,
                    )

                    plot_histo.add(
                        Histogram(
                            neutr_flow,
                            label="$\\nu$-flow",
                            colour="blue",
                            ratio_group=q[0],
                            linewidth=0.5
                        ),
                    )

                    plot_histo.draw()
                    plot_histo.savefig(self.plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}.png", transparent=False)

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
            # print(data_file["delphes"]["neutrinos"].dtype.names)
            for k in model_file.keys():
                if "log" in k: continue
                n, i = self.get_n_i(k)
                print(model_file[f"n_neutrinos_{n}_neutrino_{i}"].shape)
                # exit()
                mask_data_n = (mask_data.sum(axis=-1) == n+1)
                if len(nutruths[f"nutruth_{n}"][f"nu_{i}"]) == 0:
                    pt = data_file["delphes"]["neutrinos"]["pt"][mask_data_n][..., i]/1e3
                    print(f"pt.shape= {pt.shape}")
                    nutruths[f"nutruth_{n}"][f"nu_{i}"] ={
                            "pt": pt,
                            "eta": data_file["delphes"]["neutrinos"]["eta"][mask_data_n][..., i],
                            "phi": data_file["delphes"]["neutrinos"]["phi"][mask_data_n][..., i],
                        }
                    # print(pt)
                    # print(nutruths[f"nutruth_{n}"][f"nu_{i}"]["phi"])
                    px = model_file[f"n_neutrinos_{n}_neutrino_{i}"][:, 0, 0]/1e3
                    print(f"px.shape= {px.shape}")
                    nuflows[f"nuflows_{n}"][f"nu_{i}"] ={
                            "px": px,
                            "py": model_file[f"n_neutrinos_{n}_neutrino_{i}"][:, 0, 1]/1e3,
                            "pz": model_file[f"n_neutrinos_{n}_neutrino_{i}"][:, 0, 2]/1e3,
                        }
                else:
                    for key in nutruths[f"nutruth_{n}"][f"nu_{i}"].keys():
                        if key == "pt":
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][..., i]/1e3), axis=-1)
                        else:
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][..., i]), axis=-1)
                    for num, key in enumerate(nuflows[f"nuflows_{n}"][f"nu_{i}"].keys()):
                        nuflows[f"nuflows_{n}"][f"nu_{i}"][key] = np.concatenate((nuflows[f"nuflows_{n}"][f"nu_{i}"][key], model_file[f"n_neutrinos_{n}_neutrino_{i}"][:, 0, num]/1e3), axis=-1)
            model_file.close()
            data_file.close()
        for k in nutruths.keys():
            n_neutr = k.split("_")[-1]
            for i in range(int(n_neutr)+1):
                if len(nutruths[k][f"nu_{i}"]) == 0:
                    continue
                nutruths[k][f"nu_{i}"]["mass"]= np.zeros_like(nutruths[k][f"nu_{i}"]["pt"])
                print("NUTRUTH PX SHAPE = ")
                print(nutruths[k][f"nu_{i}"]["pt"].shape)
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["mass"] = np.zeros_like(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["px"])
                print("NUFLOWS PX SHAPE = ")
                print(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["px"].shape)
                nutruths[k][f"nu_{i}"] = vector.array(nutruths[k][f"nu_{i}"])
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"] = vector.array(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"])
        return nutruths, nuflows

    def get_n_i(self, key):
        n = int(key.split("_")[2])
        i = int(key.split("_")[-1])
        return n, i

    def get_mask_topind(self, data):
        leps, lep_m, jets_m ,jets, jets_tagged = data
        mask = []
        for i in range(self.n_leps):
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
        for i in range(self.total_neutrino_n):
            topmasses[f"{i}_lep_decays"] = {}
            wmasses[f"{i}_lep_decays"] = {}
            for j in range(i+1):
                topmasses[f"{i}_lep_decays"][f"top_{j}"] = []
                wmasses[f"{i}_lep_decays"][f"w_{j}"] = []
        # print(topmasses)
        for data_file, model_file in zip(self.data_files,self.model_files):
            # print(f"MAKING PLOTS FOR {data_file} and {model_file}")
            for nneutri in range(self.total_neutrino_n):
                with h5py.File(data_file, "r") as d_file:
                    mask = d_file["delphes"]["leptons"]["pt"] != 0.
                    mask_n = (mask.sum(axis=-1) == nneutri+1)
                    leps = vector.array({n: d_file["delphes"]["leptons"][n][mask_n] for n in d_file["delphes"]["leptons"].dtype.names})
                    jets = vector.array({n: d_file["delphes"]["jets"][n][mask_n] for n in d_file["delphes"]["jets"].dtype.names})
                    if self.neutrino_truth_data:
                        neutrino_dict = {n: d_file["delphes"]["neutrinos"][n][mask_n] for n in d_file["delphes"]["neutrinos"].dtype.names}
                        neutrino_dict["mass"] = np.zeros_like(neutrino_dict["pt"])
                        neutrinos = vector.array(neutrino_dict)
                self.n_leps = nneutri+1
                # print(mask_n)
                data = [[a, lm.flatten(), m.flatten(), b, t] for a, lm, m, b, t in zip(leps["TopIndex"], leps.px != 0, jets.px != 0., jets["TopIndex"], jets["is_tagged"])]
                jet_masks = np.array(list(map(self.get_mask_topind, data)))
                lepton_masks = np.any(jet_masks, axis = -1)
                # print(f"jets mask = {jet_masks.shape}")
                # print(f"lepton mask = {lepton_masks.shape}")
                for i in range(nneutri+1):
                    if len(jet_masks) == 0:
                        print(f"no entries for {nneutri} leptonic decays. Skipping.")
                        continue
                    # print("SUM")
                    # print(sum(lepton_masks[:,i]))
                    with h5py.File(model_file,"r") as m_file:
                        # print(model_file) 
                        if not self.neutrino_truth_data:
                            try:
                                px = np.mean(m_file[f"n_neutrinos_{nneutri}_neutrino_{i}"][..., 0], axis=-1)[lepton_masks[:, i]]/1e3
                                neutrinos = vector.array({
                                    "px": px,
                                    "py": np.mean(m_file[f"n_neutrinos_{nneutri}_neutrino_{i}"][..., 1], axis=-1)[lepton_masks[:, i]]/1e3,
                                    "pz": np.mean(m_file[f"n_neutrinos_{nneutri}_neutrino_{i}"][..., 2], axis=-1)[lepton_masks[:, i]]/1e3,
                                    "mass": np.zeros_like(px)}
                                )
                            except KeyError:
                                px = np.mean(m_file[f"n_neutrinos_{nneutri}_gen_nu_neutrino_{i}"][..., 0], axis=-1)[lepton_masks[:, i]]/1e3
                                neutrinos = vector.array({
                                    "px": px,
                                    "py": np.mean(m_file[f"n_neutrinos_{nneutri}_gen_nu_neutrino_{i}"][..., 1], axis=-1)[lepton_masks[:, i]]/1e3,
                                    "pz": np.mean(m_file[f"n_neutrinos_{nneutri}_gen_nu_neutrino_{i}"][..., 2], axis=-1)[lepton_masks[:, i]]/1e3,
                                    "mass": np.zeros_like(px)}
                                )

                        leps_px =  leps.px[:, i][lepton_masks[:,i]]/1e3
                        leps_py = leps.py[:, i][lepton_masks[:,i]]/1e3
                        leps_pz = leps.pz[:, i][lepton_masks[:,i]]/1e3
                        leps_energy = leps.energy[:, i][lepton_masks[:,i]]/1e3
                        leps_m = leps.mass[:, i][lepton_masks[:,i]]

                        jets_px = jets.px[jet_masks[:, i]]/1e3
                        jets_py = jets.py[jet_masks[:, i]]/1e3
                        jets_pz = jets.pz[jet_masks[:, i]]/1e3
                        jets_energy = jets.energy[jet_masks[:, i]]/1e3
                        jets_m = jets.mass[jet_masks[:, i]]

                        # if neutrino_truth_data:
                        #     neutrino_px = neutrinos.px[:, i][lepton_masks[:,i]]
                        #     neutrino_py = neutrinos.py[:, i][lepton_masks[:,i]]
                        #     neutrino_pz = neutrinos.pz[:, i][lepton_masks[:,i]]
                        #     neutrino_energy = neutrinos.energy[:, i][lepton_masks[:,i]]
                        # else:
                        #     neutrino_px = neutrinos.px[lepton_masks[:,i]]
                        #     neutrino_py = neutrinos.py[lepton_masks[:,i]]
                        #     neutrino_pz = neutrinos.pz[lepton_masks[:,i]]
                        #     neutrino_energy = neutrinos.energy[lepton_masks[:,i]]

                        px_top = jets_px + leps_px + neutrinos.px
                        py_top = jets_py + leps_py + neutrinos.py
                        pz_top = jets_pz+ leps_pz + neutrinos.pz
                        enery_top = jets_energy + leps_energy + neutrinos.energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

                        px_w = leps_px + neutrinos.px
                        py_w = leps_py + neutrinos.py
                        pz_w = leps_pz + neutrinos.pz
                        energy_w = leps_energy + neutrinos.energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5
                        
                        if len(topmasses[f"{nneutri}_lep_decays"][f"top_{i}"]) == 0:
                            topmasses[f"{nneutri}_lep_decays"][f"top_{i}"] = (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5
                        else:
                            topmasses[f"{nneutri}_lep_decays"][f"top_{i}"]= np.concatenate(
                                (topmasses[f"{nneutri}_lep_decays"][f"top_{i}"], (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5),
                                axis=-1
                            )
                        if len(wmasses[f"{nneutri}_lep_decays"][f"w_{i}"]) == 0:
                            wmasses[f"{nneutri}_lep_decays"][f"w_{i}"] = (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5
                        else:
                            wmasses[f"{nneutri}_lep_decays"][f"w_{i}"]= np.concatenate(
                                (wmasses[f"{nneutri}_lep_decays"][f"w_{i}"], (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5),
                                axis=-1
                            )
        return topmasses, wmasses

if __name__ == "__main__":
    plotter = Plotter(data_files, model_files)
    plotter.Run()
    plotter.plot_masses()
    plotter.plot_neutrino_quantities()

# Create the plotting folder

# print(nutruths.toDict())
# print(nuflows.toDict())

# for i in range(self.total_neutrino_n):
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
#         )
#             err_kwargs=[n.err_kwargs for n in neutrino_pair],