"""For running the neutrino weighting scheme."""
from pathlib import Path

import h5py
import numpy as np
import pyrootutils
from tqdm import tqdm

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from src.utils import read_dilepton_file


def main() -> None:
    output_dir = (
        "/home/users/l/leighm/scratch/Saved_Networks/NuFlows/nu_flows/ellipse_method/"
    )
    data_dir = "/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20220809_ttbar_dilep/"
    dataset = "events_0_selected.h5"
    num_events = 0

    # Load the file from the data
    file_data = read_dilepton_file(Path(data_dir, dataset))
    num_events = num_events or len(file_data.MET)

    # Cycle through each event in the file and get the neutrinos
    neutrinos = []
    weights = []
    for idx in tqdm(range(num_events)):

        # Initialise the starting neutrinos and their weight
        max_weight = 0
        best_neutrinos = np.zeros((2, 3))

        # Only run if there are more than two btagged jets in the event
        is_btagged = file_data.jets[idx].oth.squeeze().astype(bool)
        if is_btagged.sum() < 2:
            neutrinos.append(best_neutrinos)
            weights.append(max_weight)
            continue

        # Load the relevant data from the event
        # met = file_data.MET[idx]
        # lep = file_data.leptons[idx][:, 0]
        # anti_lep = file_data.leptons[idx][:, 1]
        # jet_A = file_data.jets[idx][:, is_btagged][:, 0]
        # jet_B = file_data.jets[idx][:, is_btagged][:, 1]

        # Add the best neutrino and weight to the list
        # neutrinos.append(best_neutrinos)
        # weights.append(max_weight)

    # Stack and add an extra dimension as expected by the sampling methods
    neutrinos = np.stack(neutrinos)[:, None, ...]

    # Save the neutrinos to the file in the same way the network's outputs are
    path = Path(output_dir, "outputs")
    path.mkdir(parents=True, exist_ok=True)
    with h5py.File(path / dataset, mode="w") as file:
        file.create_dataset("gen_nu", data=neutrinos)
        file.create_dataset("log_prob", data=np.array(weights)[..., None])


if __name__ == "__main__":
    main()
