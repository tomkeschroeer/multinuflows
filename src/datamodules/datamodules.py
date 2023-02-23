import pyrootutils
root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)
from typing import Optional, Union

import logging
log = logging.getLogger(__name__)

import h5py
from pathlib import Path

import numpy as np
import numpy.lib.recfunctions as rf

import torch as T
from torch.utils.data import Dataset
import pytorch_lightning as pl

from mattstools.mattstools.plotting import plot_multi_hists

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
    ) -> None:
        """
        Args:
            file_list: List of datasets to load
            data_dir: The location of the datafiles
            n_events: Number of events to load, default None = All
            met_kins: The vars to use for the lepton kinematics
            lep_kins: The vars to use for the lepton kinematics
            jet_kins: The vars to use for the jet kinematics
            nu_kins: The vars to use for the neutrino (target) kinematics
        """
        super().__init__()

        # Split the requested kinematic variables for each of the input types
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
        misc = []
        met = []
        lep = []
        jet = []
        nu = []
        for file in self.file_list:
            log.debug(file)
            with h5py.File(file, "r") as f:
                table = f["delphes"]
                misc.append(
                    np.vstack([table["njets"][:], table["nbjets"][:]]).T.astype("float")
                )
                met.append(rf.structured_to_unstructured(table["MET"][:]))
                lep.append(rf.structured_to_unstructured(table["leptons"][:]))
                jet.append(rf.structured_to_unstructured(table["jets"][:]))
                nu.append(rf.structured_to_unstructured(table["neutrinos"][:]))
                met_vars = table["MET"].dtype.names
                lep_vars = table["leptons"].dtype.names
                jet_vars = table["jets"].dtype.names
                nu_vars = table["neutrinos"].dtype.names
        misc = np.vstack(misc)
        met = np.vstack(met)
        lep = np.vstack(lep)
        jet = np.vstack(jet)
        nu = np.vstack(nu)

        # move the neutrino's pdgid value to the end and drop the mass
        nu = nu[..., [1, 2, 3, 0]]
        nu_vars = [nu_vars[i] for i in [1, 2, 3, 0]]

        # ensure that the lepton array is particle, anti (just like neutrino)
        order = np.argsort(lep[..., -2]) # orders by charge
        order = np.expand_dims(order, -1)
        lep = np.take_along_axis(lep, order, axis=1)
        lep, anti_lep = np.split(lep, 2, axis=1)

        # convert to specified coordinates
        log.info(" - converting data to specified coordinates...")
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


    def plot_variables(self, path: str = "") -> None:
        """Plot some histograms showing the input, context, and target
        distributions
        """

        # Ensure the path exists
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

# self.met, self.met_vars
# self.lep, self.lep_vars
# self.jet, self.jet_vars
# self.nu, self.nu_vars
        # Plot the data
        plot_multi_hists(self.met, "data", self.met_vars, path = "met.png")
        plot_multi_hists(self.lep.reshape(-1, 12), "data", self.lep_vars, path = "lep.png")

    def __len__(self) -> int:
        return len(self.met)

    def __getitem__(self, idx):
        return [data[idx] for _, data in self.data.items()]

    def get_dim(self):
        """Return the dimensions of the sample returned by the getitem functon"""
        return [s.shape[-1] for s in self[0]]


test = DileptonData(
    file_list=[
        "events_0_selected.h5",
        "events_1_selected.h5",
    ],
    data_dir="/home/users/l/leighm/scratch/Data/dilepton",
)
