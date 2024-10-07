import h5py
import numpy as np
import ROOT
import uproot
import yaml
import argparse
# Open the existing ROOT file

parser = argparse.ArgumentParser()
parser.add_argument('--sampleconfig', metavar='FEATURE', type=int, required=True,
                    help='sampleconfig')
args = parser.parse_args()
num = args.sampleconfig

sample_numbers = [
  '304014', '312440', '312441', '312442', '312443', '312444', '312445', '312446'
 ,'342284', '342285', '346344', '346345', '361106', '361107', '361108', '363355'
 ,'363356', '363357', '363358', '363359', '363360', '363489', '363494', '364100'
 ,'364101', '364102', '364103', '364104', '364105', '364106', '364107', '364108'
 ,'364109', '364110', '364111', '364112', '364113', '364114', '364115', '364116'
 ,'364117', '364118', '364119', '364120', '364121', '364122', '364123', '364124'
 ,'364125', '364126', '364127', '364128', '364129', '364130', '364131', '364132'
 ,'364133', '364134', '364135', '364136', '364137', '364138', '364139', '364140'
 ,'364141', '364156', '364157', '364158', '364159', '364160', '364161', '364162'
 ,'364163', '364164', '364165', '364166', '364167', '364168', '364169', '364170'
 ,'364171', '364172', '364174', '364175', '364176', '364177', '364178', '364179'
 ,'364181', '364182', '364183', '364184', '364185', '364186', '364187', '364188'
 ,'364189', '364190', '364191', '364192', '364193', '364194', '364195', '364196'
 ,'364197', '364198', '364199', '364200', '364201', '364202', '364203', '364204'
 ,'364205', '364206', '364207', '364208', '364209', '364210', '364211', '364212'
 ,'364213', '364214', '364215', '364250', '364253', '364254', '364255', '366140'
 ,'366141', '366142', '366143', '366144', '366145', '366146', '366147', '366148'
 ,'366149', '366150', '366151', '366152', '366153', '366154', '407342', '407343'
 ,'407344', '407348', '407349', '407350', '407354', '407355', '407356', '410081'
 ,'410155', '410156', '410157', '410218', '410219', '410220', '410408', '410464'
 ,'410465', '410470', '410480', '410482', '410557', '410558', '410560', '410644'
 ,'410645', '410646', '412043', '504346'] 

class RootFileWriter:
    def __init__(self, config_root_files, h5file):
        with open(config_root_files, 'r') as f:
            self.config_root_files = yaml.safe_load(f)
        num = config_root_files.split('_')[-1].split(".")[0]
        self.file_root_list = self.config_root_files["samples"][num]["files"]
        self.file_root_list = [
            (self.config_root_files["base_path"] +  "/" + file + ".root").replace("//","/").replace(".root.root", ".root")
            for file in self.file_root_list
        ]
        self.h5file = h5file
        self.neutrino_px = []
        self.neutrino_py = []
        self.neutrino_pz = []

    def read_h5(self):
        with h5py.File(self.h5file, "r") as f:
            self.evt_num_neutr_0 = None
            self.evt_num_neutr_1 = None
            self.evt_num_neutr_2 = None
            self.evt_num_neutr_3 = None
            if "n_neutrinos_0_evtNum" in f.keys():
                self.evt_num_neutr_0 = f["n_neutrinos_0_evtNum"][:]
                fill_one_neutr = np.full_like(f["n_neutrinos_0_neutrino_0"][:,0,0], -1.0)
                self.neutrino_px_1 = np.stack((f["n_neutrinos_0_neutrino_0"][:,0,0], fill_one_neutr, fill_one_neutr, fill_one_neutr), axis=1)
                self.neutrino_py_1 = np.stack((f["n_neutrinos_0_neutrino_0"][:,0,1], fill_one_neutr, fill_one_neutr, fill_one_neutr), axis=1)
                self.neutrino_pz_1 = np.stack((f["n_neutrinos_0_neutrino_0"][:,0,2], fill_one_neutr, fill_one_neutr, fill_one_neutr), axis=1)

            if "n_neutrinos_1_evtNum" in f.keys():
                self.evt_num_neutr_1 = f["n_neutrinos_1_evtNum"][:]
                fill_two_neutr = np.full_like(f["n_neutrinos_1_neutrino_0"][:,0,0], -1.0)
                self.neutrino_px_2 = np.stack((f["n_neutrinos_1_neutrino_0"][:,0,0], f["n_neutrinos_1_neutrino_1"][:,0,0], fill_two_neutr, fill_two_neutr), axis=1)
                self.neutrino_py_2 = np.stack((f["n_neutrinos_1_neutrino_0"][:,0,1], f["n_neutrinos_1_neutrino_1"][:,0,1], fill_two_neutr, fill_two_neutr), axis=1)
                self.neutrino_pz_2 = np.stack((f["n_neutrinos_1_neutrino_0"][:,0,2], f["n_neutrinos_1_neutrino_1"][:,0,2], fill_two_neutr, fill_two_neutr), axis=1)
            
            if "n_neutrinos_2_evtNum" in f.keys():
                self.evt_num_neutr_2 = f["n_neutrinos_2_evtNum"][:]
                fill_three_neutr = np.full_like(f["n_neutrinos_2_neutrino_0"][:,0,0], -1.0)
                self.neutrino_px_3 = np.stack((f["n_neutrinos_2_neutrino_0"][:,0,0], f["n_neutrinos_2_neutrino_1"][:,0,0], f["n_neutrinos_2_neutrino_2"][:,0,0], fill_three_neutr), axis=1)
                self.neutrino_py_3 = np.stack((f["n_neutrinos_2_neutrino_0"][:,0,1], f["n_neutrinos_2_neutrino_1"][:,0,1], f["n_neutrinos_2_neutrino_2"][:,0,1], fill_three_neutr), axis=1)
                self.neutrino_pz_3 = np.stack((f["n_neutrinos_2_neutrino_0"][:,0,2], f["n_neutrinos_2_neutrino_1"][:,0,2], f["n_neutrinos_2_neutrino_2"][:,0,2], fill_three_neutr), axis=1)

            if "n_neutrinos_3_evtNum" in f.keys():
                self.evt_num_neutr_3 = f["n_neutrinos_3_evtNum"][:]
                self.neutrino_px_4 = np.stack((f["n_neutrinos_3_neutrino_0"][:,0,0], f["n_neutrinos_3_neutrino_1"][:,0,0], f["n_neutrinos_3_neutrino_2"][:,0,0], f["n_neutrinos_3_neutrino_3"][:,0,0]), axis=1)
                self.neutrino_py_4 = np.stack((f["n_neutrinos_3_neutrino_0"][:,0,1], f["n_neutrinos_3_neutrino_1"][:,0,1], f["n_neutrinos_3_neutrino_2"][:,0,1], f["n_neutrinos_3_neutrino_3"][:,0,1]), axis=1)
                self.neutrino_pz_4 = np.stack((f["n_neutrinos_3_neutrino_0"][:,0,2], f["n_neutrinos_3_neutrino_1"][:,0,2], f["n_neutrinos_3_neutrino_2"][:,0,2], f["n_neutrinos_3_neutrino_3"][:,0,2]), axis=1)

    def check_unique_evtNum(self):
        eventNumber_all = []
        for root_file in self.file_root_list:
            with uproot.open(root_file) as file:
                # Access the tree
                tree = file[self.config_root_files['nominal_tree']]
                eventNumber = tree.arrays(["eventNumber"], library="np")["eventNumber"]
                tree.close()
                eventNumber_all.extend(eventNumber)
        if len(eventNumber_all) != len(np.unique(eventNumber_all)):
            raise ValueError("Event numbers are not unique in the ROOT files.")
        else:
            print("Event numbers are all unique in given file list!")

    def select_events_for_root(self, root_file_name):
        with uproot.open(root_file_name) as file:
            # Access the tree
            tree = file[self.config_root_files['nominal_tree']]
            eventNumber = tree.arrays(["eventNumber"], library="np")["eventNumber"]
            tree.close()
        self.neutrino_px = np.full((len(eventNumber), 4), -1.0)
        self.neutrino_py = np.full((len(eventNumber), 4), -1.0)
        self.neutrino_pz = np.full((len(eventNumber), 4), -1.0)
        if self.evt_num_neutr_0 is not None:
            mask_1_neutrinos_root = np.isin(eventNumber, self.evt_num_neutr_0)
            if sum(mask_1_neutrinos_root) > 0:
                print(f"filling entries for file {root_file_name} for 1 neutrino")
                mask_1_neutrinos_h5 = np.isin(self.evt_num_neutr_0, eventNumber[mask_1_neutrinos_root])
                self.neutrino_px[mask_1_neutrinos_root] = self.neutrino_px_1[mask_1_neutrinos_h5]
                self.neutrino_py[mask_1_neutrinos_root] = self.neutrino_py_1[mask_1_neutrinos_h5]
                self.neutrino_pz[mask_1_neutrinos_root] = self.neutrino_pz_1[mask_1_neutrinos_h5]
        if self.evt_num_neutr_1 is not None:
            mask_2_neutrinos_root = np.isin(eventNumber, self.evt_num_neutr_1)
            if sum(mask_2_neutrinos_root) > 0:
                print(f"filling entries for file {root_file_name} for 2 neutrinos")
                mask_2_neutrinos_h5 = np.isin(self.evt_num_neutr_1, eventNumber[mask_2_neutrinos_root])
                self.neutrino_px[mask_2_neutrinos_root] = self.neutrino_px_2[mask_2_neutrinos_h5]
                self.neutrino_py[mask_2_neutrinos_root] = self.neutrino_py_2[mask_2_neutrinos_h5]
                self.neutrino_pz[mask_2_neutrinos_root] = self.neutrino_pz_2[mask_2_neutrinos_h5]
        if self.evt_num_neutr_2 is not None:
            mask_3_neutrinos_root = np.isin(eventNumber, self.evt_num_neutr_2) 
            if sum(mask_3_neutrinos_root) > 0:
                print(f"filling entries for file {root_file_name} for 3 neutrinos")
                mask_3_neutrinos_h5 = np.isin(self.evt_num_neutr_2, eventNumber[mask_3_neutrinos_root])
                self.neutrino_px[mask_3_neutrinos_root] = self.neutrino_px_3[mask_3_neutrinos_h5]
                self.neutrino_py[mask_3_neutrinos_root] = self.neutrino_py_3[mask_3_neutrinos_h5]
                self.neutrino_pz[mask_3_neutrinos_root] = self.neutrino_pz_3[mask_3_neutrinos_h5]
        if self.evt_num_neutr_3 is not None:
            mask_4_neutrinos_root = np.isin(eventNumber, self.evt_num_neutr_3) 
            if sum(mask_4_neutrinos_root) > 0:
                print(f"filling entries for file {root_file_name} for 4 neutrinos")
                mask_4_neutrinos_h5 = np.isin(self.evt_num_neutr_3, eventNumber[mask_4_neutrinos_root])
                self.neutrino_px[mask_4_neutrinos_root] = self.neutrino_px_4[mask_4_neutrinos_h5]
                self.neutrino_py[mask_4_neutrinos_root] = self.neutrino_py_4[mask_4_neutrinos_h5]
                self.neutrino_pz[mask_4_neutrinos_root] = self.neutrino_pz_4[mask_4_neutrinos_h5]

        root_file = ROOT.TFile.Open(root_file_name, 'UPDATE')

        tree_old = root_file.Get(self.config_root_files['nominal_tree'])
        tree = tree_old.CloneTree(-1)
        n_entries = tree_old.GetEntries()

        # Create branches in the TTree
        neutrino_px_branch = np.zeros(4, dtype=np.float32)
        neutrino_py_branch = np.zeros(4, dtype=np.float32)
        neutrino_pz_branch = np.zeros(4, dtype=np.float32)

        tree.Branch('neutrino_px', neutrino_px_branch, 'neutrino_px[4]/F')
        tree.Branch('neutrino_py', neutrino_py_branch, 'neutrino_py[4]/F')
        tree.Branch('neutrino_pz', neutrino_pz_branch, 'neutrino_pz[4]/F')

        # Fill the branches with data
        for i in range(n_entries):
            tree.GetEntry(i)
            neutrino_px_branch[:] = self.neutrino_px[i]
            neutrino_py_branch[:] = self.neutrino_py[i]
            neutrino_pz_branch[:] = self.neutrino_pz[i]
            tree.GetBranch("neutrino_px").Fill()
            tree.GetBranch("neutrino_py").Fill()
            tree.GetBranch("neutrino_pz").Fill()

        # Write the updated TTree to the ROOT file
        root_file.cd()
        tree.Write("", ROOT.TObject.kOverwrite)
        root_file.Close()

base_dir_root = "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/"
config_root_files = base_dir_root + f'configs/a_newsamples_{sample_numbers[num]}.yaml'
base_dir_h5 = "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/"
h5file = base_dir_h5 + f"{sample_numbers[num]}_all_test_evt.h5"

root_file_writer = RootFileWriter(config_root_files, h5file)
root_file_writer.check_unique_evtNum()
root_file_writer.read_h5()
for root_file in root_file_writer.file_root_list:
    root_file_writer.select_events_for_root(root_file)