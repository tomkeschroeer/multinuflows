from typing import Union
import pyrootutils
root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging
log = logging.getLogger(__name__)

import h5py
from pathlib import Path

import numpy as np
import numpy.lib.recfunctions as rf

import torch as T
from torch.utils.data import Dataset
import pytorch_lightning as pl

from mattstools.plotting import plot_multi_hists

from src.datamodules.physics import change_from_ptetaphiE

class DileptonData(Dataset):
    """Dataset class for neutrino regression with dilepton ttbar events"""

    def __init__(
        self,
        *,
        file_list: list,
        data_dir: str,
        met_kins: Union[str, list] = "px,py",
        lep_kins: Union[str, list] = "px,py,pz,log_energy",
        jet_kins: Union[str, list] = "px,py,pz,log_energy",
        nu_kins: Union[str, list] = "px,py,pz",
        scaler_nm: str = "standard",
    ) -> None:
        """
        Args:
            file_list: List of datasets to load
            data_dir: The location of the datafiles
            met_kins: The vars to use for the lepton kinematics
            lep_kins: The vars to use for the lepton kinematics
            jet_kins: The vars to use for the jet kinematics
            nu_kins: The vars to use for the neutrino (target) kinematics
            scaler_nm: The scaler name for pre and post processing the data
        """
        super().__init__()

        # Save attributes
        self.scaler_nm = scaler_nm
        self.met_kins = met_kins.split(",") if isinstance(met_kins, str) else met_kins
        self.lep_kins = lep_kins.split(",") if isinstance(lep_kins, str) else lep_kins
        self.jet_kins = jet_kins.split(",") if isinstance(jet_kins, str) else jet_kins
        self.nu_kins = nu_kins.split(",") if isinstance(nu_kins, str) else nu_kins

        # Get the list of files to use for the dataset
        self.file_list = []
        for f in file_list:
            file = Path(data_dir, f)
            if not file.exists():
                raise ValueError(f"Can't find requested file: {file}")
            self.file_list.append(file)

        # All data loaded from the files will be stored in these tensors
        log.info(" - loading data from hdf files...")
        self.misc = []
        self.met = []
        self.lep = []
        self.jet = []
        self.nu = []
        self.lept_pdgid = [] # needed to order the leptons
        for file in self.file_list:
            log.debug(file)
            with h5py.File(file, "r") as f:
                table = f["delphes"]
                self.misc.append(
                    np.vstack([table["njets"][:], table["nbjets"][:]]).T.astype("float")
                )
                self.met.append(rf.structured_to_unstructured(table["MET"][:]))
                self.lep.append(rf.structured_to_unstructured(table["leptons"][:]))
                self.jet.append(rf.structured_to_unstructured(table["jets"][:]))
                self.nu.append(rf.structured_to_unstructured(table["neutrinos"][:]))
                self.met_vars = table["MET"].dtype.names
                self.lep_vars = table["leptons"].dtype.names
                self.jet_vars = table["jets"].dtype.names
                self.nu_vars = table["neutrinos"].dtype.names
        self.misc = np.vstack(self.misc)
        self.met = np.vstack(self.met)
        self.lep = np.vstack(self.lep)
        self.jet = np.vstack(self.jet)
        self.nu = np.vstack(self.nu)

        # move the neutrino's pdgid value to the end and drop the mass
        self.nu = self.nu[..., [1, 2, 3, 0]]
        self.nu_vars = [self.nu_vars[i] for i in [1, 2, 3, 0]]

        # ensure that the lepton array is particle, anti (just like neutrino)
        order = np.argsort(self.lep[..., -2]) # orders by charge
        order = np.expand_dims(order, -1)
        self.lep = np.take_along_axis(self.lep, order, axis=1)

        # convert to specified coordinates
        print(" - converting data to specified coordinates...")
        self.met, self.met_vars = change_from_ptetaphiE(
            self.met, self.met_vars, self.met_kins
        )
        self.lep, self.lep_vars = change_from_ptetaphiE(
            self.lep, self.lep_vars, self.lep_kins
        )
        self.jet, self.jet_vars = change_from_ptetaphiE(
            self.jet, self.jet_vars, self.jet_kins
        )
        self.nu, self.nu_vars = change_from_ptetaphiE(
            self.nu, self.nu_vars, self.nu_kins, n_dim = 3
        )

        # If the data has been scaled and shifted yet
        self.is_processed = False

    def plot_variables(self, path: str) -> None:
        """Plot some histograms showing the input, context, and target
        distributions
        """

        # Ensure the path exists
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        ## Add a flag if the data has been procesed
        nrm_flag = "_prcd" if self.is_processed else ""

        ## For all data in the dictionary
        for key, data in self.data.items():
            plot_multi_hists(
                Path(path, key + nrm_flag),  ## Jet data is masked
                [data] if key != "jets" else [data[self.jet_mask]],
                [key],
                self.variables[key],
            )

    def save_preprocess_info(self, path: str) -> dict:
        """Return and save a dict of sklearn scalers which can preprocess the data"""
        print(" - calculating and saving preprocessing scalers")

        scalers = {}
        for key, data in self.data.items():

            scalers[key] = get_scaler(self.scaler_nm)

            ## Jet data must be masked
            if key == "jets":
                scalers[key].fit(data[self.jet_mask])  ## Jet data is masked
            else:
                scalers[key].fit(data)

        ## Save the scalers
        dump(scalers, path)

        return scalers

    def apply_preprocess(self, scalers: dict) -> None:
        """Apply the pre-processing steps to the stored data
         - Will break if the required named scalers are not present in the dictionary

        args:
            stats: dict containing named tensors describing how to prepare the data
        """
        print(" - applying preprocessing scalers")
        for key, data in self.data.items():
            ## Jet data must be masked
            if key == "jets":
                self.data[key][self.jet_mask] = T.from_numpy(
                    scalers[key].transform(data[self.jet_mask])  ## mask the jets
                ).float()
            else:
                self.data[key] = T.from_numpy(scalers[key].transform(data)).float()

        ## Make sure that jet data still adheres to the mask after transform
        self.data["jets"][~self.jet_mask] = -T.inf

        ## Change the processed state and change the names of the columns
        self.is_processed = True
        for key, names in self.variables.items():
            self.variables[key] = [nm + "_prcd" for nm in names]

    def __len__(self):
        return len(self.data["MET"])

    def __getitem__(self, idx):
        return [data[idx] for _, data in self.data.items()]

    def get_dim(self):
        """Return the dimensions of the sample returned by the getitem functon"""
        return [s.shape[-1] for s in self[0]]


test = DileptonData(
    file_list=["events_0_selected.h5", "events_1_selected.h5"],
    data_dir="/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20220809_ttbar_dilep/",
)
