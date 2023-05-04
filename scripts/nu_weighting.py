"""For running the neutrino weighting scheme."""
import math
import random
from pathlib import Path

import h5py
import numpy as np
import pyrootutils
from tqdm import tqdm

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from src.datamodules.physics import Mom4Vec
from src.utils import read_dilepton_file


def get_weight(nu: Mom4Vec, anti_nu: Mom4Vec, met: Mom4Vec, sigma_met: float) -> float:
    """Return the weight of the event based on agreement with ptmiss."""
    del_x = nu.px + anti_nu.px - met.px
    del_y = nu.py + anti_nu.py - met.py
    exponent = -(del_x**2 + del_y**2) / (2 * sigma_met**2)
    return math.exp(exponent)


def solve_mass_constraint(
    nu_eta: float, lepton: Mom4Vec, jet: Mom4Vec, w_mass: float, top_mass: float
) -> Mom4Vec | None:
    """Return the neutrinos that solve the system of mass equations."""

    nu_cosh = math.cosh(nu_eta)
    nu_sinh = math.sinh(nu_eta)

    b_mass = 4.5
    b_mass_2 = b_mass**2
    w_mass_2 = w_mass**2
    top_mass_2 = top_mass**2

    lep_with_nu = lepton.E * nu_cosh - lepton.pz * nu_sinh
    jet_with_nu = jet.E * nu_cosh - jet.pz * nu_sinh

    a = (lepton.py * jet_with_nu - jet.py * lep_with_nu) / (
        jet.px * lep_with_nu - lepton.px * jet_with_nu
    )
    b = (
        lep_with_nu * (top_mass_2 - w_mass_2 - b_mass_2 - 2 * (lepton * jet))
        - jet_with_nu * w_mass_2
    ) / (2 * (lepton.px * jet_with_nu - jet.px * lep_with_nu))
    c = (lepton.px * a + lepton.py) / lep_with_nu
    d = a * a + 1 - c * c
    e = (w_mass_2 / 2 + lepton.px * b) / lep_with_nu
    f = 2 * (a * b - e * c)
    g = b * b - e * e
    det = f * f - 4 * d * g

    # 0 real solutions
    if det < 0:
        nu_array = np.zeros((0, 3))
        return Mom4Vec(nu_array)

    # 1 real solution
    if det == 0:
        py_1 = -f / (2 * d)
        px_1 = a * py_1 + b
        pt2_1 = px_1 * px_1 + py_1 * py_1
        pz_1 = math.sqrt(pt2_1) * nu_sinh
        nu_array = np.array([[px_1.item(), py_1.item(), pz_1]])
        return Mom4Vec(nu_array)

    # 2 real solutions
    if det > 0:
        tmp = math.sqrt(det) / (2.0 * d)
        py_1 = -f / (2.0 * d) + tmp
        py_2 = -f / (2.0 * d) - tmp
        px_1 = a * py_1 + b
        px_2 = a * py_2 + b
        pt2_1 = px_1 * px_1 + py_1 * py_1
        pt2_2 = px_2 * px_2 + py_2 * py_2
        pz_1 = math.sqrt(pt2_1) * nu_sinh
        pz_2 = math.sqrt(pt2_2) * nu_sinh
        nu_array = np.array(
            [[px_1.item(), py_1.item(), pz_1], [px_2.item(), py_2.item(), pz_2]]
        )
        return Mom4Vec(nu_array)


def get_jet_smear_width(jet_pt: float) -> float:
    """Return the predefined jet smearing thresholds."""
    if jet_pt < 40:
        width = 0.13
    elif jet_pt < 50:
        width = 0.14
    elif jet_pt < 60:
        width = 0.12
    elif jet_pt < 70:
        width = 0.11
    elif jet_pt < 80:
        width = 0.09
    elif jet_pt < 150:
        width = 0.08
    else:
        width = 0.06
    return width


def main() -> None:
    output_dir = (
        "/home/users/l/leighm/scratch/Saved_Networks/NuFlows/nu_flows/nu_weighting_py8/"
    )
    # data_dir = "/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20220809_ttbar_dilep/"
    data_dir = "/srv/beegfs/scratch/groups/rodem/ttbar_evt_reco/data_share/20230419_ttbar_dilep_pythia8/"
    dataset = "events_0_selected.h5"
    do_jet_smearing = False
    n_jet_smears = 1
    sigma_met = 25
    w_mass = 80.38
    nu_eta_steps = np.linspace(-5, 5, 51)
    top_mass_steps = np.linspace(171, 174, 7)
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
        met = file_data.MET[idx]
        lep = file_data.leptons[idx][:, 0]
        anti_lep = file_data.leptons[idx][:, 1]
        jet_A = file_data.jets[idx][:, is_btagged][:, 0]
        jet_B = file_data.jets[idx][:, is_btagged][:, 1]

        # Apply levels of gaussian smearing
        if not do_jet_smearing:
            n_jet_smears = 1
        for s in range(n_jet_smears):
            if do_jet_smearing:
                smear_A = random.gauss(1, get_jet_smear_width(jet_A.pt))
                smear_B = random.gauss(1, get_jet_smear_width(jet_B.pt))
                jet_A_s = jet_A * smear_A
                jet_B_s = jet_B * smear_B
                met = met - jet_A - jet_B + jet_A_s + jet_B_s
            else:
                jet_A_s = jet_A
                jet_B_s = jet_B

            # Cycle through all of the steps and smears and jet combinations
            for jet_1, jet_2 in [(jet_A_s, jet_B_s), (jet_B_s, jet_A_s)]:
                for top_mass in top_mass_steps:
                    # Get the first neutrino
                    for nu_eta in nu_eta_steps:
                        nus = solve_mass_constraint(
                            nu_eta, anti_lep, jet_1, w_mass, top_mass
                        )

                        # Skip if there are no solutions
                        if nus is None or len(nus) == 0:
                            continue

                        # Get the second neutrino
                        for anti_nu_eta in nu_eta_steps:
                            anti_nus = solve_mass_constraint(
                                anti_nu_eta, lep, jet_2, w_mass, top_mass
                            )

                            # Skip if there are no solutions
                            if anti_nus is None or len(anti_nus) == 0:
                                continue

                            # Cycle through all combinations of the solutions
                            for i in range(len(nus)):
                                nu = nus[i]
                                for j in range(len(anti_nus)):
                                    anti_nu = anti_nus[j]

                                    # Get the weight of solution
                                    weight = get_weight(nu, anti_nu, met, sigma_met)

                                    # Check all tests
                                    if weight < max_weight:
                                        continue
                                    if weight < 1e-5:
                                        continue

                                    # Remove unphysical solutions
                                    top = nu + anti_lep + jet_1
                                    anti_top = anti_nu + lep + jet_2
                                    ttbar = top + anti_top
                                    if ttbar.m.item() < 300:
                                        continue
                                    if top.E.item() < 0:
                                        continue
                                    if anti_top.E.item() < 0:
                                        continue

                                    # Save as the current best
                                    max_weight = weight
                                    best_neutrinos = np.vstack(
                                        [nu.mom[:, :3], anti_nu.mom[:, :3]]
                                    )

        # Add the best neutrino and weight to the list
        neutrinos.append(best_neutrinos)
        weights.append(max_weight)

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
