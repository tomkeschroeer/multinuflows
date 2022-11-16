import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from copy import deepcopy
from pathlib import Path
from typing import Iterable, Optional, Tuple, Mapping, Union
from joblib import dump
import h5py
import numpy.lib.recfunctions as rf

import torch as T
from torch.utils.data import Dataset

from mattstools.plotting import plot_multi_hists
from mattstools.utils import get_scaler

from src.datamodules.physics import change_cords

import logging

log = logging.getLogger(__name__)


class NuRegData(Dataset):
    """Dataset class for neutrino regression with ttbar events"""

    def __init__(
        self,
        path: str = "SetMePlease",
        file_list: Iterable = (),
        lep_vars: str = "log_pt,cos,sin,eta,log_energy",
        jet_vars: str = "log_pt,cos,sin,eta,log_energy",
        out_vars: str = "log_pt,phi,eta",
        scaler_nm: str = "standard",
        variables: Optional[Mapping] = None,
    ) -> None:
        """
        kwargs:
            dset: Which dataset to pull from, either train, test
            file_list: The list of files to combine in the dataset
            lep_vars: The variables to use for the lepton kinematics (also for MET)
            jet_vars: The variables to use for the jet kinematics
            out_vars: The variables to use for the momentum outputs
            scaler_nm: The scaler name for pre-post processing the data
            variables: An optional mapping of which data from the file should be loaded
                and therefore which variables are returned by this dataset's
                getitem method
        """
        super().__init__()

        # Change the vars to lists and save as class attributes
        self.scaler_nm = scaler_nm
        self.lep_vars = lep_vars.split(",") if isinstance(lep_vars, str) else lep_vars
        self.jet_vars = jet_vars.split(",") if isinstance(jet_vars, str) else jet_vars
        self.out_vars = out_vars.split(",") if isinstance(out_vars, str) else out_vars

        # The config which dictates which information is loaded from the files
        if variables:
            self.variables = deepcopy(variables)
        else:
            self.variables = {
                "misc": ["njets", "nbjets"],
                "MET": ["MET", "phi"],
                "leptons": ["pt", "eta", "phi", "energy", "type"],
                "jets": ["pt", "eta", "phi", "energy", "is_tagged"],
                "neutrinos": ["pt", "eta", "phi"],
            }

        # The data for this set is stored in this dictionary
        self.data = {key: [] for key in self.variables}

        # Cycle through the file list and fill up group data with lists
        for file in file_list:
            log.info(f"Loading file: {file}")

            with h5py.File(Path(path, file), "r") as f:  # pylance: ignore
                table = f["delphes"]

                # Fill the group_data dictionary using the group_names to get variables
                for dataset in self.data.keys():

                    # The misc data is actually a collection of datasets
                    if dataset == "misc":
                        new_lists = [table[ds] for ds in self.variables[dataset]]
                        self.data[dataset] += map(list, zip(*new_lists))

                    # The rest is a named tuple and we pull out specific columns
                    else:
                        self.data[dataset] += table[dataset][
                            tuple(self.variables[dataset])
                        ].tolist()

        # Cycle through the group data and turn into pytorch tensors
        for key in self.data.keys():
            self.data[key] = T.tensor(self.data[key], dtype=T.float32)

        # Calculate the jet mask based on existing pt
        self.jet_mask = self.data["jets"][..., 0] > 0

        # Convert to specified coordinates
        log.info("Converting variable coordinates")
        for key in self.data:

            # Get the new variable names based on type
            if key in ["leptons", "MET", "partons"]:
                new_vars = self.lep_vars
            elif key == "jets":
                new_vars = self.jet_vars
            elif key == "neutrinos":
                new_vars = self.out_vars
            else:
                continue

            # Change the group data tensors and the names
            self.data[key], self.variables[key] = change_cords(
                self.data[key],
                self.variables[key],
                new_vars,
            )

            # Make sure that the jets still adhere to a neg inf mask
            if key == "jets":
                self.data["jets"][~self.jet_mask] = -T.inf

        # If the data has been scaled and shifted yet
        self.is_processed = False

    def plot_variables(self, path: str) -> None:
        """Plot some histograms showing the input, context, and target
        distributions
        """

        # Ensure the path exists
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Add a flag if the data has been procesed
        nrm_flag = "_prcd" if self.is_processed else ""

        # For all data in the dictionary
        for key, data in self.data.items():
            plot_multi_hists(
                Path(path, key + nrm_flag),
                [data]
                if key != "jets"
                else [data[self.jet_mask]],  # Jet data is masked
                [key],
                self.variables[key],
            )

    def save_preprocess_info(self, path: str) -> dict:
        """Return and save a dict of sklearn scalers which can preprocess the data"""
        log.info("Calculating and saving preprocessing scalers")

        scalers = {}
        for key, data in self.data.items():

            scalers[key] = get_scaler(self.scaler_nm)

            ## Jet data must be masked
            if key == "jets":
                scalers[key].fit(data[self.jet_mask])  # Jet data is masked
            else:
                scalers[key].fit(data)

        # Save the scalers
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
            if key == "jets":
                self.data[key][self.jet_mask] = T.from_numpy(
                    scalers[key].transform(data[self.jet_mask])  ## mask the jets
                ).float()
            else:
                self.data[key] = T.from_numpy(scalers[key].transform(data)).float()

        ## Make sure that jet data still adheres to the mask after transform
        self.data["jets"][~self.jet_mask] = 0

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


if __name__ == "__main__":
    dataset = NuRegData(
        file_list=["events_0_selected.h5"],
        path="/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20220809_ttbar_dilep/",
    )
