import logging
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import sys
import os

import pytorch_lightning as pl
from mltools.mltools.torch_utils import train_valid_split
from numpy.lib.recfunctions import structured_to_unstructured as stu
from torch.utils.data import DataLoader, Dataset

from src.datamodules.physics import change_from_ptetaphiE

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from logger import get_logger

log = get_logger(__name__)


class H5TransPrepDataset(Dataset):
    """Dataset class for neutrino regression stored as H5 files."""

    def __init__(
        self,
        *,
        file_list: list,
        data_dir: str,
        n_per_file: int | None = None,
        jets_name: str = "jets",
        tracks_name: str = "tracks",
        test_mode: bool = False,
        met_kins: str | list = "px,py",
        lep_kins: str | list = "px,py,pz,log_energy",
        jet_kins: str | list = "px,py,pz,log_energy",
        nu_kins: str | list = "px,py,pz",
        n_leps: int = 4,
        n_jets: int = 11,
        true_misc: bool = False,
    ) -> None:
        """Parameters
        ----------
        file_list:
            List of datasets to load
        data_dir:
            The location of the datafiles
        n_per_file:
            Maximum number of events to load from each file
        table_name:
            The name of the table in the hdf5 file
        met_kins:
            The vars to use for the lepton kinematics
        lep_kins:
            The vars to use for the lepton kinematics
        jet_kins:
            The vars to use for the jet kinematics
        nu_kins:
            The vars to use for the neutrino (target) kinematics
        n_leps:
            The number of leptons to consider
        n_jets:
            The number of jets to consider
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
        npf = n_per_file
        # npf = 100

        log.info(f"loading {npf} events from each files...")
        self.misc = []
        self.met = []
        self.lep = []
        self.jet = []
        self.nu = []
        self.evtNum = []
        for file in self.file_list:
            log.info(file.name)
            with h5py.File(file, "r") as f:
                f_jets = f[jets_name]
                f_tracks = f[tracks_name]
                #misc vars
                misc = stu(f_jets[:npf][["nJets", "nBjets_GN2v01_85WP"]])
                misc_shape = misc.shape
                self.misc.append(misc)

                #met vars
                self.met.append(stu(f_jets[:npf][["met_met_NOSYS","met_phi_NOSYS"]]))
                self.met_vars = ["MET", "phi"]

                #track vars
                self.lep_vars = ['pt', 'eta', 'phi', 'e', 'charge','type']
                self.jet_vars = ['pt', 'eta', 'phi', 'e', 'is_tagged']
                self.common_vars = [m for m in self.jet_vars if (m in self.jet_vars and m in self.lep_vars)]
                self.common = stu(f_tracks[:npf][self.common_vars])

                #remaining lep vars
                charge = f_tracks["charge"][:npf]
                is_el = f_tracks["isEl"][:npf]
                is_mu = f_tracks["isMu"][:npf]
                lep_type = np.zeros_like(is_mu)
                lep_type[is_mu==1] = 1

                #remaining jet vars
                is_tagged = f_tracks["PCBT"][:npf] == 3 # passing 85% WP

                #masks
                is_lep = np.logical_or(is_el==1, is_mu==1)
                is_jet = (f_tracks["isJet"] == 1)[:npf]

                #select only leptons/jets
                leps_all = np.concatenate((self.common, charge[..., None], lep_type[..., None]), axis=-1)
                leps_sel = np.zeros(shape=(misc_shape[0], n_leps, len(self.lep_vars)))
                jets_all = np.concatenate((self.common, is_tagged[..., None]), axis=-1)
                jets_sel = np.zeros(shape=(misc_shape[0], n_jets, len(self.jet_vars)))
                for row in range(misc_shape[0]):
                    if sum(is_lep[row]) > n_leps:
                        log.warning(f"More than {n_leps} leptons found in event {row}")
                    if sum(is_lep[row]) > 0:
                        leps_sel[row][:sum(is_lep[row])] = leps_all[row][is_lep[row]]
                    if sum(is_jet[row]) > n_jets:
                        log.warning(f"More than {n_jets} jets found in event {row}")
                    if sum(is_jet[row]) > 0:
                        n_jets_ev = min(n_jets, sum(is_jet[row]))
                        jets_sel[row][:n_jets_ev] = jets_all[row][is_jet[row]][:n_jets_ev]
                self.lep.append(leps_sel)
                self.jet.append(jets_sel)

                #fill neutronos;
                self.nu = np.zeros(shape=(misc_shape[0], 4, 3))

                if "eventNumber" not in f_jets.dtype.names:
                    self.evtNum.append(np.zeros(shape=(len(self.nu[-1]))))
                else:
                    self.evtNum.append(f_jets["eventNumber"][:npf])
        self.misc = np.vstack(self.misc).astype(np.float32)
        self.met = np.vstack(self.met).astype(np.float32)
        self.lep = np.vstack(self.lep).astype(np.float32)
        self.jet = np.vstack(self.jet).astype(np.float32)
        self.nu = np.vstack(self.nu).astype(np.float32)
        self.evtNum = np.concatenate(self.evtNum).astype(np.float64)
        log.info(f"{len(self.met)} events loaded")

        # Jets need to be padded so create a mask
        self.jet_mask = ~np.all(self.jet == 0, axis=-1)
        
        self.lep_mask = ~np.all(self.lep == 0, axis=-1)
        self.n_neutrinos = np.full(self.lep_mask.shape[:-1], fill_value=-1)
        # self.n_neutrinis = np.zeros
        N_neutr = 4
        for i in range(1, N_neutr+1):
            mask = (self.lep_mask.sum(axis=-1) == i)
            self.n_neutrinos[mask] = i

        self.n_neutrinos_truth = np.full(self.lep_mask.shape[:-1], fill_value=-1)
        self.nu_mask = ~np.all(self.nu == 0, axis=-1)
        for i in range(1, N_neutr+1):
            mask = (self.nu_mask.sum(axis=-1) == i)
            self.n_neutrinos_truth[mask] = i

        if true_misc:
            self.misc = np.concatenate((self.misc, self.n_neutrinos_truth.reshape(-1,1)), axis=1).astype(np.float32)
        else:
            self.misc = np.concatenate((self.misc, self.n_neutrinos.reshape(-1,1)), axis=1).astype(np.float32)

        # Ensure that the lepton array is particle, anti (just like neutrino)
        # order = np.argsort(self.lep[..., -2])  # orders by charge
        # order = np.expand_dims(order, -1)
        # self.lep = np.take_along_axis(self.lep, order, axis=1)

        # convert to specified coordinates
        log.info("converting data to specified coordinates...")
        self.met, self.met_vars = change_from_ptetaphiE(
            self.met, self.met_vars, self.met_kins
        )
        self.lep, self.lep_vars = change_from_ptetaphiE(
            self.lep, self.lep_vars, self.lep_kins
        )
        self.jet, self.jet_vars = change_from_ptetaphiE(
            self.jet, self.jet_vars, self.jet_kins
        )
        # self.nu, self.nu_vars = change_from_ptetaphiE(
        #     self.nu, self.nu_vars, self.nu_kins, n_dim=3
        # )

    def __len__(self) -> int:
        return len(self.met)

    def __getitem__(self, idx: int) -> list:
        """Return dictionaries for the inputs and the targets."""
        inputs = {
            "misc": self.misc[idx],
            "met": self.met[idx],
            "leptons": (self.lep[idx], self.lep_mask[idx]),
            "jets": (self.jet[idx], self.jet_mask[idx]),
        }
        targets = {f"neutrino_{i}": self.nu[idx][i] for i in range(self.nu.shape[1])}
        n_neutrinos = self.n_neutrinos[idx]
        n_neutrinos_truth = self.n_neutrinos_truth[idx]
        evtNumber = self.evtNum[idx]
        return inputs, targets, n_neutrinos, n_neutrinos_truth, evtNumber

    def get_input_dims(self) -> tuple:
        """Return the typical dimensions of a data sample."""
        return {
            k: v[0].shape[-1] if isinstance(v, tuple) else v.shape[-1]
            for k, v in self[0][0].items()
        }

    def get_target_dims(self) -> tuple:
        """Return the typical dimensions of a data sample."""
        n_neutr = len(self[0][1].keys())
        return {
            k: v[0].shape[-1] if isinstance(v, tuple) else v.shape[-1]
            for k, v in self[0][1].items()
        }


class H5TransPrepDataModule(pl.LightningDataModule):
    def __init__(
        self,
        *,
        train_conf: Mapping,
        test_conf: Mapping,
        loader_conf: Mapping,
        val_frac: float = 0.1,
    ) -> None:
        """The datamodule for providing dilepton information.

        Parameters
        ----------
        train_conf:
            Config for the training dataset class.
        test_conf:
            Config for the testing dataset class.
        loader_conf:
            Config for the pytorch dataloader.
        val_frac:
            Fraction of dataset held out for validaiton. Defaults to 0.1.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        # Initialise a mini test set for now to infer the dimensions of the samples
        mini_conf = deepcopy(test_conf)
        mini_conf["n_per_file"] = 2
        self.miniset = H5TransPrepDataset(**mini_conf)

    def setup(self, stage: str) -> None:
        if stage in {"fit", "validate"}:
            self.dataset = H5TransPrepDataset(**self.hparams.train_conf)
            # self.dataset.plot_variables("plots")
            self.train_set, self.valid_set = train_valid_split(
                self.dataset, self.hparams.val_frac
            )
            self.n_train_samples = len(self.train_set)
            self.n_valid_samples = len(self.valid_set)

        if stage in {"test", "predict"}:
            self.test_set = H5TransPrepDataset(**self.hparams.test_conf)
            self.n_test_samples = len(self.test_set)

    def input_dimensions(self) -> tuple:
        """Return the typical dimensions of a input sample."""
        return self.miniset.get_input_dims()

    def target_dimensions(self) -> tuple:
        """Return the typical dimensions of the target sample."""
        return self.miniset.get_target_dims()

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_set, **self.hparams.loader_conf, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.valid_set, **self.hparams.loader_conf, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        self.hparams.loader_conf["drop_last"] = False
        return DataLoader(self.test_set, **self.hparams.loader_conf, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()
