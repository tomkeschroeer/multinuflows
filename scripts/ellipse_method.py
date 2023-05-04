"""For running the neutrino weighting scheme."""
from pathlib import Path

import h5py
import numpy as np
import pyrootutils
from tqdm import tqdm

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from src.analytic_nu import doubleNeutrinoSolutions
from src.utils import read_dilepton_file


def main() -> None:
    output_dir = "/home/users/l/leighm/scratch/Saved_Networks/NuFlows/nu_flows/ellipse_method_both_jets/"
    data_dir = "/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20220809_ttbar_dilep/"
    dataset = "events_0_selected.h5"
    num_events = 0
    try_both_jets = True

    # Load the file from the data
    file_data = read_dilepton_file(Path(data_dir, dataset))
    num_events = num_events or len(file_data.MET)

    # Cycle through each event in the file and get the neutrinos
    neutrinos = []
    weights = []
    for idx in tqdm(range(num_events)):
        # Initialise the starting neutrinos and their weight
        best_neutrinos = np.zeros((4, 2, 3))
        nu_weight = np.zeros(4)

        # Only run if there are more than two btagged jets in the event
        is_btagged = file_data.jets[idx].oth.squeeze().astype(bool)
        if is_btagged.sum() < 2:
            neutrinos.append(best_neutrinos)
            weights.append(nu_weight)
            continue

        # Load the relevant data from the event
        met = file_data.MET[idx]
        lep = file_data.leptons[idx][:, 0]
        anti_lep = file_data.leptons[idx][:, 1]

        # Get the indices of the jet pairings
        lep_jet_idx = file_data.lep_jet[idx]
        antilep_jet_idx = file_data.antilep_jet[idx]
        lep_jet = file_data.jets[idx][:, lep_jet_idx]
        antilep_jet = file_data.jets[idx][:, antilep_jet_idx]

        # Use the jet associations to get the neutrino solutions
        try:
            sol = np.array(
                doubleNeutrinoSolutions(
                    bs=(lep_jet, antilep_jet),
                    mus=(lep, anti_lep),
                    met=(met.px.item(), met.py.item()),
                ).nunu_s
            )

            # The neutrino solutions come out swapped and we need them to be: nu, anti
            best_neutrinos[: len(sol)] = sol[:, [1, 0]]
            nu_weight[: len(sol)] = 1

        except Exception:
            if try_both_jets:
                try:
                    sol = np.array(
                        doubleNeutrinoSolutions(
                            bs=(antilep_jet, lep_jet),
                            mus=(lep, anti_lep),
                            met=(met.px.item(), met.py.item()),
                        ).nunu_s
                    )

                    # The neutrino solutions come out swapped and we need them to be: nu, anti
                    best_neutrinos[: len(sol)] = sol[:, [1, 0]]
                    nu_weight[: len(sol)] = 1
                except Exception:
                    pass
            else:
                pass

        # Add to the list
        neutrinos.append(best_neutrinos)
        weights.append(nu_weight)

    # Stack and add an extra dimension as expected by the sampling methods
    neutrinos = np.stack(neutrinos)
    weights = np.stack(weights)

    # Save the neutrinos to the file in the same way the network's outputs are
    path = Path(output_dir, "outputs")
    path.mkdir(parents=True, exist_ok=True)
    with h5py.File(path / dataset, mode="w") as file:
        file.create_dataset("gen_nu", data=neutrinos)
        file.create_dataset("log_prob", data=weights)


if __name__ == "__main__":
    main()
