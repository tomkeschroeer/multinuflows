from h5py import File
import numpy as np
import vector
from tqdm import tqdm
from numpy.lib.recfunctions import unstructured_to_structured as uts

root = "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_onwflow/"
output_dir = "nu2flows_models/all_nus_toms_trueleps/outputs/plots_hists"

input_files = ["/home/users/s/schroeer/scratch/PhD/NuFlows/data/tranformer_data/tttt.h5"]
model_files = ["/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_onwflow/nu2flows_models/oneflow_all_mc23/outputs/tttt.h5"]

class Writer:
    def __init__(self, output_dir, input_file, model_file):
        self.root = root
        self.output_dir = output_dir
        self.input_file = input_file
        self.model_file = model_file

    def Run(self,n_tot=None):
        N_neutr = 4
        # Combine the two neutrino types into a single list
        with File(self.input_file, "r") as input_file:
            with File(self.model_file, "r") as model_file:
                tracks = input_file["tracks"]
                eventNumbers = input_file["jets"]["eventNumber"]
                neutr_all_px = np.full((len(eventNumbers), 4), np.nan)
                neutr_all_py = np.full((len(eventNumbers), 4), np.nan)
                neutr_all_pz = np.full((len(eventNumbers), 4), np.nan)
                evtNums = np.zeros(len(eventNumbers))
                from tqdm import trange
                for num in trange(N_neutr):
                    for n_neutr in range(num+1):
                        key = f"n_neutrinos_{num}_neutrino_{n_neutr}"
                        if key in model_file.keys():
                            evnts = model_file[f"n_neutrinos_{num}_evtNum"]
                            evnts_pos = np.isin(eventNumbers, evnts)
                            neutr_all_px[:,n_neutr][evnts_pos] = model_file[key][:,0,0]
                            neutr_all_py[:,n_neutr][evnts_pos] = model_file[key][:,0,1]
                            neutr_all_pz[:,n_neutr][evnts_pos] = model_file[key][:,0,2]
                            evtNums[evnts_pos] = evnts
                neutrinos = vector.array({"px":neutr_all_px, "py":neutr_all_py, "pz":neutr_all_pz, "mass": np.zeros_like(neutr_all_px)})
                dummy_entry = np.array([0,0,0,0])
                # dummy_entry_min = np.array([-1,-1,-1,-1])
                dummy_entry_true = np.array([True, True, True, True])
                dummy_entry_ones = np.array([1,1,1,1])
                pt = tracks["pt"]
                eta = tracks["eta"]
                phi = tracks["phi"]
                energy = tracks["e"]
                isJet = tracks["isJet"]
                isMuon = tracks["isMu"]
                isElectron = tracks["isEl"]
                # PCBT = tracks["PCBT"]
                valid = tracks["valid"]
                isNeutrino = isElectron.copy()
                isNeutrino[isNeutrino == 1] = 0
                # charge = tracks["charge"]
                # isTight = tracks["isTight"]
                # DFCommonAddAmbiguity = tracks["DFCommonAddAmbiguity"]
                # vertex_Top = tracks["vertex_Tops"]
                nan_starts = np.array([np.isnan(row).argmax() for row in pt])
                print(pt[0])
                tracks_nt = []
                for i, nan_start in zip(trange(len(nan_starts)), nan_starts):
                    pt[i, nan_start:nan_start+N_neutr] = neutrinos[i].pt
                    eta[i, nan_start:nan_start+N_neutr] = neutrinos[i].eta
                    phi[i, nan_start:nan_start+N_neutr] = neutrinos[i].phi
                    energy[i, nan_start:nan_start+N_neutr] = neutrinos[i].energy
                    isJet[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isMuon[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isElectron[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isNeutrino[i, nan_start:nan_start+N_neutr] = dummy_entry_ones
                    valid[i, nan_start:nan_start+N_neutr] = dummy_entry_true
                    remain = tracks[i]
                    # tracks_nt.append(tuple((pt, eta, phi, energy, remain["PCBT"], isJet, remain["isBottom"], remain["charge"], remain["isTight"], remain["DFCommonAddAmbiguity"], isElectron, isMuon, isNeutrino, remain["vertex_Tops"], remain["isFromTop"], valid)))

                tracks_nt_unstr = np.concatenate([
                    np.expand_dims(pt, axis=-1),
                    np.expand_dims(eta, axis=-1), 
                    np.expand_dims(phi, axis=-1), 
                    np.expand_dims(energy, axis=-1), 
                    np.expand_dims(tracks["PCBT"], axis=-1), 
                    np.expand_dims(isJet, axis=-1), 
                    np.expand_dims(tracks["isBottom"], axis=-1), 
                    np.expand_dims(tracks["charge"], axis=-1), 
                    np.expand_dims(tracks["isTight"], axis=-1),
                    np.expand_dims(tracks["DFCommonAddAmbiguity"], axis=-1), 
                    np.expand_dims(isElectron, axis=-1), 
                    np.expand_dims(isMuon, axis=-1), 
                    np.expand_dims(isNeutrino, axis=-1), 
                    np.expand_dims(tracks["vertex_Tops"], axis=-1), 
                    np.expand_dims(tracks["isFromTop"], axis=-1), 
                    np.expand_dims(valid, axis=-1)
                ], axis=-1
                )
                dtype=[('pt', '<f4'), ('eta', '<f4'), ('phi', '<f4'), ('e', '<f4'), ('PCBT', '<f4'), ('isJet', '<i4'), ('isBottom', '<i4'), ('charge', '<f4'), ('isTight', '<f4'), ('DFCommonAddAmbiguity', '<i4'), ('isEl', '<i4'), ('isMu', '<i4'), ('isNeutrino', '<i4'), ('vertex_Tops', '<i4'), ('isFromTop', '<i4'), ('valid', '?')]
                tracks_nt = uts(tracks_nt_unstr, dtype=dtype)
                filename = self.input_file.replace(".h5", "_neutrinos.h5")
                with File(filename, "w") as output_file:
                    output_file.create_dataset("tracks", data=tracks_nt)
                    output_file.create_dataset("jets", data=input_file["jets"])

    def get_n_i(self, key):
        n = int(key.split("_")[2])
        i = int(key.split("_")[-1])
        return n, i


if __name__ == "__main__":
    plotter = Writer(output_dir, input_file=input_files[0], model_file=model_files[0])
    plotter.Run()