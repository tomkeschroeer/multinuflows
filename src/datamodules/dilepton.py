from typing import Mapping, Optional, Union
import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

import logging

log = logging.getLogger(__name__)

import h5py
from pathlib import Path

import numpy as np
import numpy.lib.recfunctions as rf

import torch as T
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

from mattstools.plotting import plot_multi_hists
from mattstools.torch_utils import train_valid_split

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
            met_kins: The vars to use for the lepton kinematics
            lep_kins: The vars to use for the lepton kinematics
            jet_kins: The vars to use for the jet kinematics
            nu_kins: The vars to use for the neutrino (target) kinematics
            scaler_nm: The scaler name for pre and post processing the data
        """
        super().__init__()

        # Save attributes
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
        self.lept_pdgid = []  # needed to order the leptons
        for file in self.file_list:
            log.debug(file)
            with h5py.File(file, "r") as f:
                table = f["delphes"]
                self.misc.append(
                    np.vstack([table["njets"][:], table["nbjets"][:]]).T.astype("float")
                )
                self.misc_vars = ["njets", "nbjets"]
                self.met.append(rf.structured_to_unstructured(table["MET"][:]))
                self.lep.append(rf.structured_to_unstructured(table["leptons"][:]))
                self.jet.append(rf.structured_to_unstructured(table["jets"][:]))
                self.nu.append(rf.structured_to_unstructured(table["neutrinos"][:]))
                self.met_vars = table["MET"].dtype.names
                self.lep_vars = table["leptons"].dtype.names
                self.jet_vars = table["jets"].dtype.names
                self.nu_vars = table["neutrinos"].dtype.names
        self.misc = np.vstack(self.misc).astype(np.float32)
        self.met = np.vstack(self.met).astype(np.float32)
        self.lep = np.vstack(self.lep).astype(np.float32)
        self.jet = np.vstack(self.jet).astype(np.float32)
        self.nu = np.vstack(self.nu).astype(np.float32)

        # Jets need to be padded so create a mask
        self.jet_mask = ~np.all(self.jet == 0, axis=-1)

        # Neutrinos are always ordered particle -> antiparticle, so drop pdgid
        self.nu = self.nu[..., [1, 2, 3]]
        self.nu_vars = [self.nu_vars[i] for i in [1, 2, 3]]

        # ensure that the lepton array is particle, anti (just like neutrino)
        order = np.argsort(self.lep[..., -2])  # orders by charge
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
            self.nu, self.nu_vars, self.nu_kins, n_dim=3
        )

        # Ensure zero padding of the jets post transformation
        self.jet[~self.jet_mask] = 0

        # Flatten the lepton and neutrino data
        self.lep = self.lep.reshape(len(self.lep), -1)
        self.nu = self.nu.reshape(len(self.nu), -1)

    def plot_variables(self, path: str) -> None:
        """Plot some histograms showing the input, context, and target
        distributions
        """

        # Ensure the path exists
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Plot each data type individually
        plot_multi_hists([self.misc], "misc", self.misc_vars, path=Path(path, "misc"))
        plot_multi_hists([self.met], "met", self.met_vars, path=Path(path, "met"))
        plot_multi_hists(
            [self.lep], "lep", 2 * [*self.lep_vars], path=Path(path, "lep")
        )
        plot_multi_hists([self.nu], "nu", 2 * [*self.nu_vars], path=Path(path, "nu"))
        plot_multi_hists(
            self.jet[self.jet_mask],  # mask the jets
            "jet",
            self.jet_vars,
            path=Path(path, "jet"),
        )

    def __len__(self) -> int:
        return len(self.met)

    def __getitem__(self, idx: int) -> list:
        """Return a list of information pulled from the ndarrays"""
        return [
            self.misc[idx],
            self.met[idx],
            self.lep[idx],
            self.jet[idx],
            self.nu[idx],
        ]

    def get_dim(self) -> list:
        """Return the dimensions of the sample returned by the getitem functon"""
        return [s.shape[-1] for s in self[0]]


class DileptonDataModule(pl.LightningDataModule):
    def __init__(
        self,
        *,
        train_conf: Mapping,
        test_conf: Mapping,
        loader_conf: Mapping,
        val_frac: float = 0.1,
    ) -> None:
        """The datamodule for providing dilepton information

        Args:
            train_conf: Config for the training dataset class.
            test_conf: Config for the testing dataset class.
            loader_conf: Config for the pytorch dataloader.
            val_frac: Fraction of dataset held out for validaiton. Defaults to 0.1.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        # Save the configs used to init the network
        self.loader_conf = loader_conf
        self.train_conf = train_conf
        self.test_conf = test_conf

        # Initialise the datasets now as we need to infer the dimensions
        self.dataset = DileptonData(**train_conf)
        self.dataset.plot_variables("plots")
        self.train_set, self.valid_set = train_valid_split(self.dataset, val_frac)
        self.n_train_samples = len(self.train_set)
        self.n_valid_samples = len(self.valid_set)
        self.dims = self.dataset.get_dim()

    def setup(self, stage: str) -> None:
        if stage == "test":
            self.test_set = DileptonData(**self.test_conf)
            self.n_test_samples = len(self.test_set)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_set, **self.loader_conf, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.valid_set, **self.loader_conf, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        self.loader_conf["drop_last"] = False
        return DataLoader(self.test_set, **self.loader_conf, shuffle=False)
