import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from pathlib import Path

import h5py
import numpy as np
import numpy.lib.recfunctions as rf
from dotmap import DotMap

from src.datamodules.physics import Mom4Vec


def read_dilepton_file(file_path: Path, require_tops: bool = False) -> DotMap:
    """Reads in data from an HDF file, returning the collection of information
    as a DotMap object."""

    # Read the delphes table as a dotmap object
    file_data = DotMap()
    with h5py.File(file_path, "r") as f:
        table = f["delphes"]
        for key in table.keys():
            try:
                file_data[key] = rf.structured_to_unstructured(table[key][:])
            except Exception:
                file_data[key] = table[key][:]

            # Neutrinos has superfluous PDGID at the front which must be removed
            # They also don't have energy!
            if key == "neutrinos":
                file_data[key] = file_data[key][..., 1:4]

            # Leptons need to be ordered particle/antiparticle just like neutrino
            if key == "leptons":
                order = np.argsort(file_data[key][..., -2])  # orders by charge
                order = np.expand_dims(order, -1)
                file_data[key] = np.take_along_axis(file_data[key], order, axis=1)

    # Change the particle entries to 4 vector objects
    for key in ["MET", "neutrinos", "leptons", "jets"]:
        if key in list(file_data.keys()):
            file_data[key] = Mom4Vec(file_data[key], is_cartesian=False)
            file_data[key].to_cartesian()

    # Apply a mask to the data
    if require_tops:
        has_top = (file_data.jets_indices == 0).sum(axis=-1).astype("bool")
        has_antitop = (file_data.jets_indices == 1).sum(axis=-1).astype("bool")
        has_both = has_top & has_antitop
        for key in list(file_data.keys()):
            if key == "truth_quarks":  # Truth quarks has an odd shape????
                continue
            file_data[key] = file_data[key][has_both]
        file_data.top_mask = has_both
    else:
        file_data.top_mask = np.full(len(file_data[key]), True)

    return file_data
