from h5py import File
import numpy as np
import numpy.ma as ma
import vector
from tqdm import tqdm
from numpy.lib.recfunctions import unstructured_to_structured as uts
from glob import glob
from collections import Counter
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--samplenum', metavar='FEATURE', type=int, default=None,
                    help='samplenum')
args = parser.parse_args()

input_files = list(set(glob("/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data/*.h5")) - set(glob("/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data/*neutrinos.h5"))
- set(glob("/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data/*neutrinos_newmask.h5"))
- set(glob("/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data/*neutrinos_onlyev.h5")))

substract_in_files = glob("/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data/*neutrinos_newmask.h5")
input_files = [inf for inf in input_files if inf.replace(".h5", "_neutrinos_newmask.h5") not in substract_in_files]

model_files = [inp.replace(
        "/home/users/s/schroeer/scratch/PhD/NuFlows/data/transformer_data", 
        "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_onwflow/nu2flows_models/oneflow_all_mc23_ttH_m500_morejets/outputs/outputs_transformer"
    ) for inp in input_files]

class Writer:
    def __init__(self, input_files, model_files, samplenum):
        self.input_files = input_files
        self.model_files = model_files
        self.samplenum = samplenum

    def Run(self):
        # for inpf, modelf in zip(self.input_files, self.model_files):
        self.write_files(self.input_files[self.samplenum], self.model_files[self.samplenum])

    def write_files(self, inpf, modelf):
        N_neutr = 4
        # Combine the two neutrino types into a single list
        with File(inpf, "r") as input_file:
            print(f"Reading {inpf}")
            # if "ttH_mH600" in inpf or "ttH_mH800" in inpf or "ttW_bkg" in inpf or "tttt.h5" in inpf or "ttttclass" in inpf:
            #     print(f"Skipping {inpf} because file already created")
            #     return
            with File(modelf, "r") as model_file:
                tracks = input_file["tracks"]
                eventNumbers = input_file["jets"]["eventNumber"]
                # if len(eventNumbers) != len(np.unique(eventNumbers)):
                #     print(f"Skipping {inpf} because of duplicate event numbers")
                #     return
                neutr_all_px = np.full((len(eventNumbers), 4), np.nan)
                neutr_all_py = np.full((len(eventNumbers), 4), np.nan)
                neutr_all_pz = np.full((len(eventNumbers), 4), np.nan)
                evtNums = np.zeros(len(eventNumbers))
                from tqdm import trange
                first_jet_pt = np.take_along_axis(tracks["pt"], np.argmax(tracks["isJet"] == 1,axis=1)[:,None], axis=1).ravel()
                first_jet_eta = np.take_along_axis(tracks["eta"], np.argmax(tracks["isJet"] == 1,axis=1)[:,None], axis=1).ravel()
                for num in trange(N_neutr):
                    for n_neutr in range(num+1):
                        key = f"n_neutrinos_{num}_neutrino_{n_neutr}"
                        if key in model_file.keys():
                            evnts = model_file[f"n_neutrinos_{num}_evtNum"]
                            jet_model_pt_eta = model_file[f"n_neutrinos_{num}_jet_pt_eta"][:,0]
                            model_vars = np.hstack((jet_model_pt_eta, np.expand_dims(evnts, axis=1)))
                            data_vars = np.stack((first_jet_pt, first_jet_eta, eventNumbers), axis =-1)
                            evnts_pos = np.sum(np.isin(data_vars, model_vars), axis=-1) == 3
                            # evnts_pos = np.isin(eventNumbers, evnts)
                            # if not np.array_equal(evnts, eventNumbers[evnts_pos]):
                            #     print(f"Event numbers do not match for {inpf} and {modelf}")
                            #     return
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
                tracks_nt = []
                for i, nan_start in zip(trange(len(nan_starts)), nan_starts):
                    pt[i, nan_start:nan_start+N_neutr] = neutrinos[i].pt
                    eta[i, nan_start:nan_start+N_neutr] = neutrinos[i].eta
                    phi[i, nan_start:nan_start+N_neutr] = neutrinos[i].phi
                    energy[i, nan_start:nan_start+N_neutr] = neutrinos[i].energy
                    isJet[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isMuon[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isElectron[i, nan_start:nan_start+N_neutr] = dummy_entry
                    isNeutrino[i, nan_start:nan_start+N_neutr] = np.array([0 if np.isnan(n) else 1 for n in neutrinos[i].pt])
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
                filename = inpf.replace(".h5", "_neutrinos_newmask.h5")
                with File(filename, "w") as output_file:
                    output_file.create_dataset("tracks", data=tracks_nt)
                    output_file.create_dataset("jets", data=input_file["jets"])

    def get_n_i(self, key):
        n = int(key.split("_")[2])
        i = int(key.split("_")[-1])
        return n, i
    
    
    def find_duplicates_and_indices(self,arr1, arr2):
    # Step 1: Find elements that appear more than once in arr1
        counts = Counter(arr1)
        duplicates = [x for x, count in counts.items() if count > 1]
        indices_in_arr1 = {dup: [i for i, val in enumerate(arr1) if val == dup] for dup in duplicates if dup in arr1}
        # Step 2: Find indices of these duplicates in arr2
        indices_in_arr2 = {dup: [i for i, val in enumerate(arr2) if val == dup] for dup in duplicates if dup in arr2}
        return duplicates,indices_in_arr1, indices_in_arr2


if __name__ == "__main__":
    plotter = Writer(input_files=input_files, model_files=model_files, samplenum=int(args.samplenum))
    plotter.Run()


# Python program for the above approach
def printRepeating(arr):
    repeating_set = set()
    for i in range(len(arr)):
        repeating = False
        for j in range(i + 1, len(arr)):
            if arr[i] == arr[j]:
                if not repeating:
                    repeating_set.add(arr[i])
                repeating = True
                break  
    for item in repeating_set:
        print(item, end=" ")