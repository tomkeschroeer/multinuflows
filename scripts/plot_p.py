"""
Create a simple plot comparing the test set neutrino kinematics to truth
"""

# import pyrootutils

# root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)

from pathlib import Path
import h5py
import numpy as np
from  numpy.lib.recfunctions import structured_to_unstructured as s2u
import vector
import torch as T
from puma import Histogram, HistogramPlot
import matplotlib.pyplot as plt

# from src.datamodules.physics import Mom4Vec
# from src.utils import read_dilepton_file
from utils import plot_n, draw_n
import json



root = "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/"

data_files_reco = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410470_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407350_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410156_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312440_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410219_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410465_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407342_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/412043_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407356_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/346344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312441_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410558_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410646_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410220_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410408_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/304014_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410155_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407348_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410560_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410218_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/504346_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312442_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410482_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312446_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410157_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312445_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/410081_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/407343_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/346345_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312444_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_evtN/312443_all_test.h5",
]


model_files_reco = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410470_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407349_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407350_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410156_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312440_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410219_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410465_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407342_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/412043_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407356_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/346344_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312441_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407344_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410558_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410646_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410220_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410408_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/304014_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410155_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407348_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410560_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410218_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/504346_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312442_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410482_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312446_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410157_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312445_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/410081_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407355_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407354_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/407343_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/346345_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312444_all_test_evt.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/312443_all_test_evt.h5",
]

data_files_reco_mc20 = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522036_all_test.h5",
]

model_files_reco_mc20 = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad/outputs/mc23a_522036_all_test.h5"
]

data_files_reco_mc20_drop4 = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_pordered/mc23a_522036_all_test.h5",
]

model_files_reco_mc20_drop4 = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/mc23a_522036_all_test.h5"
]

model_files_reco_mc20_onlydilep = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/mc23a_522036_all_test.h5",
]

data_files_reco_mc20_nojetcut = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_nojetcuts/mc23a_522036_all_test.h5",
]

model_files_reco_mc20_nojetcut = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/mc23a_522036_all_test.h5",
]

model_files_reco_mc20_nojetcut_only2 = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525358_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_522028_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601354_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525359_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525955_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525360_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_602636_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525357_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601352_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_602635_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601229_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601353_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601230_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601355_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_523243_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_601351_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_522040_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_602638_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_602637_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_700997_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_522032_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_525361_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_522024_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/mc23a_522036_all_test.h5",
]

data_files_mc20_stat = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410558_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412069_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410156_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/346344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407343_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412043_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410654_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410464_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411037_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410655_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410218_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411035_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411073_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411078_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412068_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410465_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412002_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411086_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411076_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410470_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410157_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411036_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410155_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411085_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410482_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412071_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410647_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410472_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410220_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411087_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410646_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/346345_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407342_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412070_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407350_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410560_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/412067_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411077_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/410219_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/411074_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_toms_stat/407348_all_test.h5",
]

model_files_mc20_stat = [
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410558_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412069_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410156_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/346344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407343_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412043_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410654_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410464_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411037_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410655_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410218_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411035_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411073_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411078_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412068_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410465_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412002_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411086_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407349_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411076_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410470_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410157_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411036_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410155_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411085_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410482_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412071_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410647_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410472_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410220_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411087_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410646_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/346345_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407342_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412070_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407350_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407344_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410560_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/412067_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411077_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/410219_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/411074_all_test.h5",
    "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/407348_all_test.h5",
]

data_files_reco_mc20_zprime = [
    "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_mc20_zprime/zprime_all_test.h5",
]

model_files_reco_mc20_zprime = [
    '/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs_zprime/zprime_all_test.h5'
]
# data_files_reco = [
#      "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered/zprime_all.h5"]
    #   "/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_test/312441_all_test_evt.h5"]
    # /home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps/410470_all_test_evt.h5"]
# model_files_reco = [
#     "/home/users/s/schroeer/PhD_scripts/NuFlows/nu2flows_bsm4t_oneem/nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/zprime_all.h5"]

model_dir_true = "nu2flows_models/all_nus_toms_trueleps/outputs/plots_hists"
model_dir_reco = "nu2flows_models/all_nus_toms_recoleps/outputs/plots_hists"
model_dir_reco_pt_ordered = 'nu2flows_models/all_nus_toms_recoleps_ptordered/outputs/plots_hists'
model_dir_reco_p_ordered = 'nu2flows_models/all_nus_toms_recoleps_pordered/outputs/plots_hists'
model_dir_reco_all_ordered_scaled = 'nu2flows_models/all_nus_toms_recoleps_all_ord_scaled_test/outputs/plots_hists'
model_dir_reco_all_order = 'nu2flows_models/all_nus_toms_recoleps_all_ord/outputs/plots_hists_test'
scaling_all_ordered = '/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/outputs_tom_reco_leps_allpordered_test/scale_dict.json'
plot_zprime = 'zprime_plots'
dir_ex = '/home/users/s/schroeer/PhD_scripts/bsm4top-mva_onefile/ex_plots'
model_dir_pordered_mc20_regrad = 'nu2flows_models/mc20_tom_allnus_req_grad/outputs/plots_hists'
model_dir_pordered_mc20_drop4_regrad = 'nu2flows_models/mc20_tom_allnus_drop4_req_grad/outputs/plots_hists'
model_dir_pordered_mc20_onlydilep_regrad = 'nu2flows_models/mc20_tom_allnus_req_grad_onlydilep/outputs/plots_hists'
model_dir_nojetcut_mc20_reqgrad = "nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/plots_hists"
model_dir_nojetcut_mc20_only2 = "nu2flows_models/mc20_tom_allnus_nojetcut_only2/outputs/plots_hists"
model_dir_nojetcut_zprime = "nu2flows_models/mc20_tom_allnus_req_grad_nojetcut/outputs/plots_hists_zprime"
model_dir_mc20_stat = "nu2flows_models/mc20_tom_allnus_req_grad_stat/outputs/plots_hists"

var_bins = {
    "energy" : np.linspace(0, 800, 30),
    "px" : np.linspace(-300, 300, 30),#-600, 600, 30),
    "py" : np.linspace(-300, 300, 30),
    "pz" : np.linspace(-500, 500, 30),
    "pt" : np.linspace(0, 500, 30),#-600, 600, 30),
    "eta" : np.linspace(-10,10, 30),
    "phi" : np.linspace(-3.5, 3.5, 20),
    "2D_energy" : np.linspace(0, 250, 20),
    "2D_px" : np.linspace(-100, 100, 50),
    "2D_py" : np.linspace(-250, 250, 30),
    "2D_pz" : np.linspace(-250, 250, 30),
    "W_mass": np.linspace(0, 200, 30),
    "top_mass": np.linspace(0, 3500, 30),
}

def DeltaR(vec1, vec2):
    if vec1[0] != 0.0 and vec2[0] != 0.0:
        if vec1[2] == vec2[2]: #and vec1[3] == vec2[3]:
            DelR = np.sqrt((vec1[0] - vec2[0])**2 + (vec1[1] - vec2[1])**2)
            if DelR < 0.3:
                return DelR
            else:
                return 999.
    return 999.

CalcDeltaR = np.frompyfunc(DeltaR, 2, 1)



class Plotter:
    def __init__(self, data_files, model_files, model_dir, scale_dict = None):
        self.data_files = data_files
        self.model_files = model_files
        self.plot_dir = Path(f"{root}{model_dir}")
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.neutrino_truth_data = False 
        self.nutruths = None
        self.nuflows = None
        self.topmasses = None
        self.wmasses = None
        self.total_neutrino_n = 4
        if scale_dict is not None:
            with open(scale_dict) as sc:
                self.scale_dict = json.load(sc)

    def Run(self):
        n_tot = 15_000
        self.nutruths, self.nuflows = self.get_truth_flows(n_tot)
        # self.topmasses, self.wmasses = self.get_top_w_masses()

    def plot_inputs(self):
        inputs = {}
        for data_file in self.data_files:
            with h5py.File(data_file, "r") as f:
                for key in f["delphes"].keys():
                    if key == "weights": continue
                    # print(f"key = {key}")
                    if key in ['njets', 'nbjets']:
                        if key not in inputs.keys():
                            inputs[key] = f["delphes"][key][:]
                        else:
                            inputs[key] = np.concatenate((inputs[key], f["delphes"][key][:]))
                    else:
                        if not key == "MET":
                            mask = f["delphes"][key]["pt"] != 0.
                        else:
                            mask = f["delphes"][key]["MET"] != 0.
                        for k in f["delphes"][key].dtype.names:
                            # print(f"k = {k}")
                            data = f["delphes"][key][k][:]
                            if f"{key}_{k}" not in inputs.keys():
                                inputs[f"{key}_{k}"] = data[mask]
                            else:
                                inputs[f"{key}_{k}"] = np.concatenate((inputs[f"{key}_{k}"], data[mask]))
        # inputs["neutrinos_px"] = inputs[f"neutrinos_px"] * np.cos(inputs[f"neutrinos_phi"])
        # inputs["neutrinos_py"] = inputs[f"neutrinos_py"] * np.sin(inputs[f"neutrinos_phi"])
        # inputs["neutrinos_pz"] = inputs[f"neutrinos_p"] * np.sinh(inputs[f"neutrinos_eta"])
        for k,v in inputs.items():
            if k in ["njets", "nbjets"]:
                plot_histo = HistogramPlot(
                    n_ratio_panels=0,
                    ylabel="Number of jets",
                    xlabel=k,
                    logy=False,
                    leg_ncol=1,
                    figsize=(5.5, 4.5),
                    bins=np.linspace(0,1,20),
                    y_scale=1.5,
                    norm=False,
                    atlas_second_tag="$\\sqrt{s}=13$ TeV, $t\\bar{t}$, $f_{c}=0.018$",
                )
                plot_histo.add(
                    Histogram(
                        v,
                        label=k,
                        colour="blue",
                        ratio_group=k,
                    )
                )
                plot_histo.draw()
                plot_histo.savefig(self.plot_dir / f"{k}.png")
            else:
                plot_histo = HistogramPlot(
                    n_ratio_panels=0,
                    ylabel="Number of jets",
                    xlabel=k,
                    logy=False,
                    leg_ncol=1,
                    figsize=(5.5, 4.5),
                    bins=np.linspace(min(inputs[k]), max(inputs[k]), 20),
                    y_scale=1.5,
                    norm=False,
                    atlas_second_tag="$\\sqrt{s}=13$ TeV, $t\\bar{t}$, $f_{c}=0.018$",
                )
                plot_histo.add(
                    Histogram(
                        inputs[k],
                        label=k,
                        colour="blue",
                        ratio_group=k,
                    )
                )
                plot_histo.draw() 
                plot_histo.savefig(self.plot_dir / f"{k}.png")
                            
                        # plot_histo = HistogramPlot(
                        #     n_ratio_panels=0,
                        #     ylabel="Number of jets",
                        #     xlabel=f"{k} [GeV]",
                        #     logy=False,
                        #     leg_ncol=1,
                        #     figsize=(5.5, 4.5),
                        #     bins=var_bins[k],
                        #     y_scale=1.5,
                        #     norm=False,
                        #     atlas_second_tag="$\\sqrt{s}=13$ TeV, $t\\bar{t}$, $f_{c}=0.018$",
                        # )
                        # plot_histo.add(
                        #     Histogram(
                        #         v,
                        #         label=f"{k} of {key}",
                        #         colour="blue",
                        #         ratio_group=k,
                        #     )
                        # )
                        # plot_histo.draw()
                        # plot_histo.savefig(self.plot_dir / f"{key}_{k}.png")

    def plot_masses(self):
        for keys, dis in self.topmasses.items():
            for k,v in dis.items():
                plot_histo = HistogramPlot(
                        n_ratio_panels=0,
                        ylabel="Number of jets",
                        xlabel="mass $m$ [GeV]",
                        logy=False,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        underoverflow=True,
                        bins=var_bins["top_mass"],
                        norm=False,
                        y_scale=1.5,
                        atlas_second_tag="$\\sqrt{s}=13$ TeV,\n $t\\bar{t}$, $f_{c}=0.018$",
                    )

                n_decs = int(keys.split("_")[0])
                plot_histo.add(
                    Histogram(
                        v,
                        label=f"$t$ mass, {n_decs} lep. decays, top {k[-1]}",
                        colour="blue",

                        ratio_group="top",
                    )
                )

                plot_histo.draw()
                plot_histo.savefig(self.plot_dir / f"{keys}_{k}_top_truth.png" if self.neutrino_truth_data else self.plot_dir / f"{keys}_{k}_top_flow.png")

        for keys, dis in self.wmasses.items():
            for k,v in dis.items():
                plot_histo = HistogramPlot(
                        n_ratio_panels=0,
                        ylabel="Normalised number of jets",
                        xlabel="mass [GeV]",
                        logy=False,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        bins=var_bins["W_mass"],
                        y_scale=1.5,
                        norm=False,
                        atlas_second_tag="$\\sqrt{s}=13$ TeV, \n$t\\bar{t}$, $f_{c}=0.018$",
                    )

                n_decs = int(keys.split("_")[0])
                plot_histo.add(
                    Histogram(
                        v,
                        label=f"$W$ mass, {n_decs} lep. decays, $W$ {k[-1]}",
                        colour="red",
                        linestyle="-",
                        alpha=0.5,
                        # edgecolor="black"
                    )
                )

                plot_histo.draw()
                plot_histo.savefig(self.plot_dir / f"{keys}_{k}_w_truth.png" if self.neutrino_truth_data else self.plot_dir / f"{keys}_{k}_w_flow.png")
        
    def plot_neutrino_quantities(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                # for q in [("phi","$\\phi$")]:
                for q in [("energy", "Energy [MeV]"), ("px","$p_x$ [MeV]"), ("py","$p_y$ [MeV]"), ("pz","$p_z$ [MeV]")]:
                # for q in [("pt","$p_T$ [MeV]"), ("eta","$\\eta$"), ("phi","$\\phi$")]:
                    print(f"plot var {q[0]}")
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].energy
                    elif q[0] == "px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].px
                    elif q[0] == "py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].py
                    elif q[0] == "pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pz
                    elif q[0] == "pt":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pt, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pt
                    elif q[0] == "eta":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].eta, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].eta
                    elif q[0] == "phi":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].phi, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].phi
                    # exit()
                    print(f"min = {min(neutr_flow.flatten())} and max = {max(neutr_flow.flatten())}")
                    tag = "$\\sqrt{s}=13$ TeV, "+ f"{i+1} neutrinos, neutrino {j+1}" + "\n$\\bar{t}t$, $f_{c}=0.018$"
                    # neutr_flow = neutr_flow[neutr_truth < -240]
                    # neutr_truth = neutr_truth[neutr_truth < -240]
                    plot_histo = HistogramPlot(
                        n_ratio_panels=1,
                        ylabel="Number of jets",
                        xlabel=q[1],
                        logy=True,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        bins=var_bins[q[0]],
                        y_scale=1.5,
                        norm=False,
                        underoverflow=True,
                        atlas_second_tag=tag,
                    )
                    h = Histogram(
                            neutr_truth,
                            label="$\\nu$ truth",
                            # colour="red",
                            ratio_group=q[0],
                            colour="grey",
                            alpha=0.5,
                            histtype="stepfilled", 
                            linestyle="-"
                        )
                    plot_histo.add(
                        h,
                        reference = True,
                    )
                    for fl in range(neutr_flow.shape[-1]):
                        plot_histo.add(
                            Histogram(
                                neutr_flow[:,fl],
                                label="$\\nu$-flow",
                                colour="blue",
                                ratio_group=q[0],
                                linewidth=0.5,
                            ),
                            key=f"flow_{fl}"
                        )
                    mask = neutr_truth != 0.
                    neutr_truth = neutr_truth[mask]
                    # mask = neutr_flow != 0.
                    neutr_flow = neutr_flow[mask]

                    plot_histo_masked = HistogramPlot(
                        n_ratio_panels=1,
                        ylabel="Number of jets",
                        xlabel=q[1],
                        logy=True,
                        leg_ncol=1,
                        figsize=(5.5, 4.5),
                        bins=var_bins[q[0]],
                        y_scale=1.5,
                        norm=False,
                        underoverflow=True,
                        atlas_second_tag=tag,
                    )
                    if sum(neutr_truth != 0.) > 0:
                        h = Histogram(
                                neutr_truth,
                                label="$\\nu$ truth",
                                # colour="red",
                                ratio_group=q[0],
                                colour="grey",
                                alpha=0.5,
                                histtype="stepfilled", 
                                linestyle="-"
                            )
                        plot_histo_masked.add(
                            h,
                            reference = True,
                        )
                    for fl in range(neutr_flow.shape[-1]):
                        plot_histo_masked.add(
                            Histogram(
                                neutr_flow[:,fl],
                                label="$\\nu$-flow",
                                colour="blue",
                                ratio_group=q[0],
                                linewidth=0.5,
                            ),
                            key=f"flow_{fl}"
                        )
                    # Add the histograms
                    
                    # plot_histo.add(
                    #     Histogram(
                    #         neutr_flow,
                    #         label="$\\nu$-flow",
                    #         colour="blue",
                    #         ratio_group=q[0],
                    #         linewidth=0.5
                    #     ),
                    # )

                    draw_n(plot_histo)
                    draw_n(plot_histo_masked)
                    plot_histo.savefig(self.plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}.png", transparent=False)
                    plot_histo_masked.savefig(self.plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}_masked.png", transparent=False)

    def plot_neutrino_quantities_per_event(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                length = len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"])
                rand_idx = np.random.randint(0, length, min(length, 15))
                for q in [("energy", "Energy [MeV]"), ("px","$p_x$ [MeV]"), ("py","$p_y$ [MeV]"), ("pz","$p_z$ [MeV]")]:
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"][rand_idx].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"][rand_idx].energy
                    elif q[0] == "px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"][rand_idx].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"][rand_idx].px
                    elif q[0] == "py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"][rand_idx].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"][rand_idx].py
                    elif q[0] == "pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"][rand_idx].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"][rand_idx].pz
                    plot_dir = Path(f"{self.plot_dir}/events_{i}_neutrinos_neutr_{j}")
                    plot_dir.mkdir(parents=True, exist_ok=True)
                    tag = "$\\sqrt{s}=13$ TeV, "+ f"{i+1} neutrinos, neutrino {j+1}" + "\n$\\bar{t}t$, $f_{c}=0.018$"
                    for k in range(len(neutr_flow)):
                        plot_histo = HistogramPlot(
                            n_ratio_panels=0,
                            ylabel="Normalised number of jets",
                            xlabel=q[1],
                            logy=False,
                            leg_ncol=1,
                            figsize=(5.5, 4.5),
                            bins=var_bins[q[0]],
                            y_scale=1.5,
                            norm=True,
                            underoverflow=True,
                            atlas_second_tag=tag,
                        )

                        # plot_histo.add(
                        #     Histogram(
                        #         np.reple(neutr_truth[i]),
                        #         label="$\\nu$ truth",
                        #         # colour="red",
                        #         ratio_group=q[0],
                        #         colour="grey",
                        #         alpha=0.5,
                        #         histtype="stepfilled", 
                        #         linestyle="-",
                        #     ),
                        #     reference = True,
                        # )
                        # plot_histo.axis_top.add_line(plt.Line2D([neutr_truth[k], neutr_truth[k]], [0,1], color="blue", linewidth=0.5))
                        plot_histo.draw_vlines(xs=[neutr_truth[k]], labels=["$\\nu$-Truth"])
                        plot_histo.add(
                            Histogram(
                                neutr_flow[k,:],
                                label="$\\nu$-flow",
                                colour="blue",
                                ratio_group=q[0],
                                linewidth=0.5,
                            )
                        )
                        plot_histo.draw()
                        print(f"{plot_dir}/{q[0]}_nneutr_{i+1}_n{j+1}_event_{rand_idx[k]}.png")
                        plot_histo.savefig(plot_dir / f"{q[0]}_nneutr_{i+1}_n{j+1}_event_{rand_idx[k]}.png", transparent=False)
    
    def plot_neutrino_quantities_2D(self):
        for i in range(self.total_neutrino_n):
            for j in range(i+1):
                # for q in [("2D_energy", "Energy [MeV]"), ("2D_px","$p_x$ [MeV]"), ("2D_py","$p_y$ [MeV]"), ("2D_pz","$p_z$ [MeV]")]:
                for q in [("2D_px","$p_x$ [MeV]")]:
                    if len(self.nutruths[f"nutruth_{i}"][f"nu_{j}"]) == 0:
                        continue
                    if q[0] == "2D_energy":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].energy, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].energy
                    elif q[0] == "2D_px":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].px, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].px
                    elif q[0] == "2D_py":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].py, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].py
                    elif q[0] == "2D_pz":
                        neutr_truth, neutr_flow = self.nutruths[f"nutruth_{i}"][f"nu_{j}"].pz, self.nuflows[f"nuflows_{i}"][f"nu_{j}"].pz

                    self.plot_2D_hist(neutr_flow, neutr_truth, i, j, q, f"plot_{q[0]}_n_neutr_{i}_n{j}")
                    mask = neutr_truth != 0.
                    neutr_truth = neutr_truth[mask]
                    neutr_flow = neutr_flow[mask]
                    self.plot_2D_hist(neutr_flow, neutr_truth, i, j, q, f"plot_{q[0]}_n_neutr_{i}_n{j}_masked")


    def plot_2D_hist(self, neutr_flow, neutr_truth, i, j, q, plot_name):
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
                        
        x = neutr_flow.flatten()
        y = np.repeat(neutr_truth, len(neutr_flow[0]), axis=-1).flatten()

        hist, xbins, ybins = np.histogram2d(
            x,
            y,
            bins=var_bins[q[0]],
        )
        c = ax.pcolor(xbins, ybins, hist.T/sum(hist.flatten()), cmap="coolwarm")
        fig.colorbar(c, ax=ax)
        ax.set_xlabel(f"$\\nu$ flows {q[1]}")
        ax.set_ylabel(f"$\\nu$ truth {q[1]}")
        ax.set_title(f"{i} neutrinos, neutrino {j}")

        if len(xbins) < 11 and len(ybins) < 11:
            for yb in range(len(ybins)-1):
                for xb in range(len(xbins)-1):
                    ax.text(xbins[xb]+(xbins[xb+1]-xbins[xb])/2,ybins[yb]+(xbins[xb+1]-xbins[xb])/2, np.round(hist[xb,yb]/sum(hist.flatten()), 2), 
                            color="black", ha="center", va="center", fontweight="bold")
        fig.tight_layout()
        fig.savefig(f"{self.plot_dir}/{plot_name}")
        plt.close(fig)

        hist_norm_pr = (hist.T/hist.sum(axis=1)).T
        hist_norm_tr = (hist/hist.T.sum(axis=1))

        # # Axis labels and titles
        ax.set_xlabel(f"$\\nu$ flows {q[1]}")
        ax.set_ylabel(f"$\\nu$ truth {q[1]}")
        ax.set_title(f"{i} neutrinos, neutrino {j}")

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        c = ax.pcolor(xbins, ybins, hist_norm_tr.T, cmap="coolwarm")
        fig.colorbar(c, ax=ax)
        ax.set_xlabel(f"$\\nu$ flows {q[1]}")
        ax.set_ylabel(f"$\\nu$ truth {q[1]}")
        ax.set_title(f"{i} neutrinos, neutrino {j}, normed over truth values")

        if len(xbins) < 11 and len(ybins) < 11:
            for yb in range(len(ybins)-1):
                for xb in range(len(xbins)-1):
                    ax.text(xbins[xb]+(xbins[xb+1]-xbins[xb])/2,ybins[yb]+(xbins[xb+1]-xbins[xb])/2, np.round(hist_norm_tr[xb,yb], 2), 
                            color="black", ha="center", va="center", fontweight="bold")
        fig.tight_layout()
        fig.savefig(f"{self.plot_dir}/{plot_name}_norm_tr")
        plt.close(fig)

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        c = ax.pcolor(xbins, ybins, hist_norm_pr.T, cmap="coolwarm")
        fig.colorbar(c, ax=ax)
        ax.set_xlabel(f"$\\nu$ flows {q[1]}")
        ax.set_ylabel(f"$\\nu$ truth {q[1]}")
        ax.set_title(f"{i} neutrinos, neutrino {j}, normed over predicted values")

        if len(xbins) < 11 and len(ybins) < 11:
            for yb in range(len(ybins)-1):
                for xb in range(len(xbins)-1):
                    ax.text(xbins[xb]+(xbins[xb+1]-xbins[xb])/2,ybins[yb]+(xbins[xb+1]-xbins[xb])/2, np.round(hist_norm_pr[xb,yb], 2), 
                            color="black", ha="center", va="center", fontweight="bold")

        fig.tight_layout()
        fig.savefig(f"{self.plot_dir}/{plot_name}_norm_pr.pdf")
        plt.close(fig)

    def get_truth_flows(self,n_tot=None):
        nuflows = {}
        nutruths = {}
        for i in range(self.total_neutrino_n):
            # nuflows[f"nuflows_{i}"] = {}
            nuflows[f"nuflows_{i}"] = {
                    "name": "nu2flows",
                    "label": r"$\nu^2$-Flows",
                    "hist_kwargs": {"color": "b"},
                }
            nutruths[f"nutruth_{i}"]= {
                    "name": "truth_nu",
                    "label": r"$\nu$-Truth",
                    "hist_kwargs": {"color": "grey", "fill": True, "alpha": 0.5},
                    "err_kwargs": {"color": "grey", "hatch": "///"},
                }
            for j in range(i+1):
                nuflows[f"nuflows_{i}"][f"nu_{j}"] = {}
                nutruths[f"nutruth_{i}"][f"nu_{j}"] = {}

        # Combine the two neutrino types into a single list
        for data_file, model_file in zip(self.data_files, self.model_files):
            data_file = h5py.File(data_file, "r")
            model_file = h5py.File(model_file, "r")
            mask_data = (data_file["delphes"]["leptons"]["pt"] != 0)
            for k in model_file.keys():
                if "log" in k or "evtNum" in k: continue
                n, i = self.get_n_i(k)
                mask_data_n = (mask_data.sum(axis=-1) == n+1)
                if len(nutruths[f"nutruth_{n}"][f"nu_{i}"]) == 0:
                    pt = data_file["delphes"]["neutrinos"]["pt"][mask_data_n][:n_tot,..., i]/1e3
                    nutruths[f"nutruth_{n}"][f"nu_{i}"] = {
                            "pt": pt,
                            "eta": data_file["delphes"]["neutrinos"]["eta"][mask_data_n][:n_tot,..., i],
                            "phi": data_file["delphes"]["neutrinos"]["phi"][mask_data_n][:n_tot,..., i],
                            # "eventNumber": data_file["delphes"]["eventNumber"][mask_data_n][:],
                        }
                    px =  model_file[f"n_neutrinos_{n}_neutrino_{i}"][:n_tot,..., 0]/1e3
                    nuflows[f"nuflows_{n}"][f"nu_{i}"] = {
                            "px": px,
                            "py": model_file[f"n_neutrinos_{n}_neutrino_{i}"][:n_tot,..., 1]/1e3,
                            "pz": model_file[f"n_neutrinos_{n}_neutrino_{i}"][:n_tot,..., 2]/1e3,
                            # "eventNumber": model_file[f"n_neutrinos_{n}_evtNum"][:],
                        }

                else:
                    for key in nutruths[f"nutruth_{n}"][f"nu_{i}"].keys():
                        if key == "pt":
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][:n_tot,..., i]/1e3), axis=-1)
                        # elif key == "eventNumber":
                        #     nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["eventNumber"][mask_data_n][:]), axis=-1)
                        else:
                            nutruths[f"nutruth_{n}"][f"nu_{i}"][key] = np.concatenate((nutruths[f"nutruth_{n}"][f"nu_{i}"][key], data_file["delphes"]["neutrinos"][key][mask_data_n][:n_tot,..., i]), axis=-1)
                    for num, key in enumerate(nuflows[f"nuflows_{n}"][f"nu_{i}"].keys()):
                        # if key == "eventNumber":
                        #     nuflows[f"nuflows_{n}"][f"nu_{i}"][key] = np.concatenate((nuflows[f"nuflows_{n}"][f"nu_{i}"][key], model_file[f"n_neutrinos_{n}_evtNum"][:]), axis=-1)
                        # else:
                        nuflows[f"nuflows_{n}"][f"nu_{i}"][key] = np.concatenate((nuflows[f"nuflows_{n}"][f"nu_{i}"][key], model_file[f"n_neutrinos_{n}_neutrino_{i}"][:n_tot,..., num]/1e3), axis=-2)
            model_file.close()
            data_file.close()
        for k in nutruths.keys():
            n_neutr = k.split("_")[-1]
            for i in range(int(n_neutr)+1):
                if len(nutruths[k][f"nu_{i}"]) == 0:
                    continue
                nutruths[k][f"nu_{i}"]["mass"]= np.zeros_like(nutruths[k][f"nu_{i}"]["pt"])
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["mass"] = np.zeros_like(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"]["px"])
                nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"] = vector.array(nuflows[f"nuflows_{n_neutr}"][f"nu_{i}"])
                nutruths[k][f"nu_{i}"] = vector.array(nutruths[k][f"nu_{i}"])
        return nutruths, nuflows

    def get_n_i(self, key):
        n = int(key.split("_")[2])
        i = int(key.split("_")[-1])
        return n, i

    def get_mask_topind(self, data):
        jets_m ,jets, jets_tagged, leps, leps_p = data #, topind = data
        mask = []
        args = np.argsort(leps_p)[[3,2,1,0]]
        leps_order = leps[args]
        for i in leps_order:
            m = (jets == i)
            if i == 0:
                m[~jets_m] = False
            if np.sum(m) > 1:
                m = np.logical_and(m, jets_tagged)
            if np.sum(m) > 1:
                m = np.zeros_like(m)
            mask.append(m)
        return mask
    
    def get_mask_topind_lep(self, data):
        leps, lep_p, lep_m, jet_m = data
        mask_lep = []
        args = np.argsort(lep_p)[[3,2,1,0]]
        leps_order = leps[args]
        for ind, i in enumerate(leps_order):
            m_lep = (leps == i)
            if sum(jet_m[ind]) == 0:
                m_lep = np.zeros_like(m_lep)
            if i == 0:
                m_lep[~lep_m] = False
            if np.sum(m_lep) > 1:
                m_lep = np.zeros_like(m_lep)
            mask_lep.append(m_lep)
        return mask_lep

    def get_top_w_masses(self):
        topmasses, wmasses = {}, {}
        n_neutrr = 4
        for n in range(n_neutrr):
            topmasses[f"{n+1}_lep_decays"] = {}
            wmasses[f"{n+1}_lep_decays"] = {}
        neutrino_truth_data = False
        for data_file, model_file in zip(self.data_files,self.model_files):
            with h5py.File(data_file, "r") as d_file:
                nneutri = max(np.sum(d_file["delphes"]["leptons"]["pt"] != 0, axis=-1))
                for n_tot in range(1,nneutri+1):
                # nneutri = d_file["delphes"]["leptons"].shape[1]
                    mask_n = np.sum((d_file["delphes"]["leptons"]["pt"] != 0), axis=-1) == n_tot
                    if sum(mask_n) == 0: continue
                    leps = {n: d_file["delphes"]["leptons"][n][mask_n][:,:4] for n in d_file["delphes"]["leptons"].dtype.names}
                    # leps = {n: d_file["delphes"]["truth_leptons"][n][mask_n][:,:4] for n in d_file["delphes"]["truth_leptons"].dtype.names}
                    if "truth_leptons" in d_file["delphes"].keys():# and "TopIndex" not in leps.keys():
                        leps_truth = vector.array({n: d_file["delphes"]["truth_leptons"][n][:,:4][mask_n] for n in d_file["delphes"]["truth_leptons"].dtype.names})
                        leps["TopIndex"] = np.zeros_like(leps["pt"])
                        leps["pdgId"] = np.zeros_like(leps["pt"])
                        leps["mask"] = leps["mask"].astype(int)
                        leps = vector.array(leps)
                        leps = self.reco_truth_matching(leps_reco=leps, leps_truth=leps_truth)
                    else:
                        leps = vector.array(leps)
                    jets = vector.array({n: d_file["delphes"]["jets"][n][mask_n] for n in d_file["delphes"]["jets"].dtype.names})
                    if neutrino_truth_data:
                        neutrino_dict = {n: d_file["delphes"]["neutrinos"][n][mask_n] for n in d_file["delphes"]["neutrinos"].dtype.names}
                        neutrino_dict["mass"] = np.zeros_like(neutrino_dict["pt"])
                        neutrinos_truth = vector.array(neutrino_dict)
                    # data = [[m.flatten(), b, t, toplep, lepsp, lepspdgid] for m, b, t, toplep, lepsp, lepspdgid in zip(jets.px != 0., jets["TopIndex"], jets["is_tagged"],leps["TopIndex"], leps.p, leps["pdgId"])]
                    # jet_masks = np.array(list(map(get_mask_topind, data)))
                    # data_lep = [[a, p_lep, pdgid_lep, m_lep.flatten(), m_jets] for a, p_lep,  pdgid_lep, m_lep, m_jets in zip(leps["TopIndex"], leps.p, leps["pdgId"], leps.px != 0, jet_masks)]
                    # lep_masks = np.array(list(map(get_mask_topind_lep, data_lep)))
                    # mask = np.sum(lep_masks, axis=2, dtype=bool)
                    data = [[m.flatten(), b, t, toplep, lepsp] for m, b, t, toplep, lepsp in zip(jets.px != 0., jets["TopIndex"], jets["is_tagged"],leps["TopIndex"], leps.p,)]
                    jet_masks = np.array(list(map(self.get_mask_topind, data)))
                    data_lep = [[a, p_lep, m_lep.flatten(), m_jets] for a, p_lep, m_lep, m_jets in zip(leps["TopIndex"], leps.p, leps.px != 0, jet_masks)]
                    lep_masks = np.array(list(map(self.get_mask_topind_lep, data_lep)))
                    mask = np.sum(lep_masks, axis=2, dtype=bool)
                    jet_masks[~mask] = np.zeros_like(jet_masks[0,0])
                    neutrino_masks = np.any(lep_masks, axis = -1)
                    sort_lep = np.argsort(leps.pt)[:,[3,2,1,0]]
                    indeces = list(range(len(sort_lep)))
                    for i in range(n_tot):
                        with h5py.File(model_file,"r") as m_file:
                            if f"n_neutrinos_{n_tot-1}_neutrino_{i}" not in m_file.keys():
                                continue
                            shape = m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"].shape
                            if not neutrino_truth_data:
                                neutrinos = vector.array({
                                    "px": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 0]/1e3,
                                    "py": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 1]/1e3,
                                    "pz": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 2]/1e3,
                                    "mass": np.zeros(shape=(shape[0]))
                                })
                        leps_px = leps.px[lep_masks[:,i]]/1e3
                        leps_py = leps.py[lep_masks[:,i]]/1e3
                        leps_pz = leps.pz[lep_masks[:,i]]/1e3
                        leps_energy = leps.energy[lep_masks[:,i]]/1e3
                        leps_m = leps.mass[lep_masks[:,i]]/1e3

                        jets_px = jets.px[jet_masks[:, i]]/1e3
                        jets_py = jets.py[jet_masks[:, i]]/1e3
                        jets_pz = jets.pz[jet_masks[:, i]]/1e3
                        jets_energy = jets.energy[jet_masks[:, i]]/1e3
                        jets_m = jets.mass[jet_masks[:, i]]/1e3

                        if neutrino_truth_data:
                            neutrino_px = neutrinos.px[:, i][neutrino_masks[:,i]]
                            neutrino_py = neutrinos.py[:, i][neutrino_masks[:,i]]
                            neutrino_pz = neutrinos.pz[:, i][neutrino_masks[:,i]]
                            neutrino_energy = neutrinos.energy[:, i][neutrino_masks[:,i]]
                        else:
                            neutrino_px = neutrinos.px[neutrino_masks[:,i]]
                            neutrino_py = neutrinos.py[neutrino_masks[:,i]]
                            neutrino_pz = neutrinos.pz[neutrino_masks[:,i]]
                            neutrino_energy = neutrinos.energy[neutrino_masks[:,i]]

                        px_top = jets_px + leps_px + neutrino_px
                        py_top = jets_py + leps_py + neutrino_py
                        pz_top = jets_pz + leps_pz + neutrino_pz
                        enery_top = jets_energy + leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

                        px_w = leps_px + neutrino_px
                        py_w = leps_py + neutrino_py
                        pz_w = leps_pz + neutrino_pz
                        energy_w = leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

                        if topmasses[f"{n_tot}_lep_decays"].get(f"top_{i}") is None:
                            topmasses[f"{n_tot}_lep_decays"][f"top_{i}"] = (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5
                        else:
                            topmasses[f"{n_tot}_lep_decays"][f"top_{i}"] = np.concatenate((topmasses[f"{n_tot}_lep_decays"][f"top_{i}"], (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5), axis=-1)
                        if wmasses[f"{n_tot}_lep_decays"].get(f"w_{i}") is None:
                            wmasses[f"{n_tot}_lep_decays"][f"w_{i}"] = (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5
                        else:
                            wmasses[f"{n_tot}_lep_decays"][f"w_{i}"] = np.concatenate((wmasses[f"{n_tot}_lep_decays"][f"w_{i}"], (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5), axis=-1)
        return topmasses, wmasses

    # def get_top_w_masses(self):
    #     topmasses, wmasses = {}, {}
    #     n_neutrr = 4
    #     for n in range(n_neutrr):
    #         topmasses[f"{n+1}_lep_decays"] = {}
    #         wmasses[f"{n+1}_lep_decays"] = {}
    #     neutrino_truth_data = False
    #     for data_file, model_file in zip(self.data_files,self.model_files):
    #         with h5py.File(data_file, "r") as d_file:
    #             nneutri = max(np.sum(d_file["delphes"]["leptons"]["pt"] != 0, axis=-1))
    #             for n_tot in range(1,nneutri+1):
    #                 mask_n = np.sum((d_file["delphes"]["leptons"]["pt"] != 0), axis=-1) == n_tot
    #                 if sum(mask_n) == 0: continue
    #                 leps = {n: d_file["delphes"]["leptons"][n][mask_n][:,:4] for n in d_file["delphes"]["leptons"].dtype.names}
    #                 # leps = {n: d_file["delphes"]["truth_leptons"][n][mask_n][:,:4] for n in d_file["delphes"]["truth_leptons"].dtype.names}
    #                 if "truth_leptons" in d_file["delphes"].keys():# and "TopIndex" not in leps.keys():
    #                     leps_truth = vector.array({n: d_file["delphes"]["truth_leptons"][n][:,:4][mask_n] for n in d_file["delphes"]["truth_leptons"].dtype.names})
    #                     leps["TopIndex"] = np.zeros_like(leps["pt"])
    #                     leps = vector.array(leps)
    #                     leps = self.reco_truth_matching(leps_reco=leps, leps_truth=leps_truth)
    #                 else:
    #                     leps = vector.array(leps)
    #                 jets = vector.array({n: d_file["delphes"]["jets"][n][mask_n] for n in d_file["delphes"]["jets"].dtype.names})
    #                 if neutrino_truth_data:
    #                     neutrino_dict = {n: d_file["delphes"]["neutrinos"][n][mask_n] for n in d_file["delphes"]["neutrinos"].dtype.names}
    #                     neutrino_dict["mass"] = np.zeros_like(neutrino_dict["pt"])
    #                     neutrinos_truth = vector.array(neutrino_dict)
    #                 data = [[m.flatten(), b, t, toplep, lepsp] for m, b, t, toplep, lepsp in zip(jets.px != 0., jets["TopIndex"], jets["is_tagged"],leps["TopIndex"], leps.p,)]
    #                 jet_masks = np.array(list(map(self.get_mask_topind, data)))
    #                 data_lep = [[a, p_lep, m_lep.flatten(), m_jets] for a, p_lep, m_lep, m_jets in zip(leps["TopIndex"], leps.p, leps.px != 0, jet_masks)]
    #                 lep_masks = np.array(list(map(self.get_mask_topind_lep, data_lep)))
    #                 mask = np.sum(lep_masks, axis=2, dtype=bool)
    #                 jet_masks[~mask] = np.zeros_like(jet_masks[0,0])
    #                 neutrino_masks = np.any(lep_masks, axis = -1)
    #                 sort_lep = np.argsort(leps.pt)[:,[3,2,1,0]]
    #                 indeces = list(range(len(sort_lep)))
    #                 for i in range(n_tot):
    #                     with h5py.File(model_file,"r") as m_file:
    #                         if f"n_neutrinos_{n_tot-1}_neutrino_{i}" not in m_file.keys():
    #                             continue
    #                         shape = m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"].shape
    #                         if not neutrino_truth_data:
    #                             neutrinos = {
    #                                 "px": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 0]/1e3,
    #                                 "py": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 1]/1e3,
    #                                 "pz": m_file[f"n_neutrinos_{n_tot-1}_neutrino_{i}"][:, 0, 2]/1e3,
    #                             }
    #                             neutrinos["mass"] = np.zeros(shape=(shape[0]))
    #                             neutrinos = vector.array(neutrinos)
    #                     leps_px = leps.px[lep_masks[:,i]]/1e3
    #                     leps_py = leps.py[lep_masks[:,i]]/1e3
    #                     leps_pz = leps.pz[lep_masks[:,i]]/1e3
    #                     leps_energy = leps.energy[lep_masks[:,i]]/1e3
    #                     leps_m = leps.mass[lep_masks[:,i]]/1e3

    #                     jets_px = jets.px[jet_masks[:, i]]/1e3
    #                     jets_py = jets.py[jet_masks[:, i]]/1e3
    #                     jets_pz = jets.pz[jet_masks[:, i]]/1e3
    #                     jets_energy = jets.energy[jet_masks[:, i]]/1e3
    #                     jets_m = jets.mass[jet_masks[:, i]]/1e3

    #                     if neutrino_truth_data:
    #                         neutrino_px = neutrinos.px[:, i][neutrino_masks[:,i]]
    #                         neutrino_py = neutrinos.py[:, i][neutrino_masks[:,i]]
    #                         neutrino_pz = neutrinos.pz[:, i][neutrino_masks[:,i]]
    #                         neutrino_energy = neutrinos.energy[:, i][neutrino_masks[:,i]]
    #                     else:
    #                         neutrino_px = neutrinos.px[neutrino_masks[:,i]]
    #                         neutrino_py = neutrinos.py[neutrino_masks[:,i]]
    #                         neutrino_pz = neutrinos.pz[neutrino_masks[:,i]]
    #                         neutrino_energy = neutrinos.energy[neutrino_masks[:,i]]

    #                     px_top = jets_px + leps_px + neutrino_px
    #                     py_top = jets_py + leps_py + neutrino_py
    #                     pz_top = jets_pz + leps_pz + neutrino_pz
    #                     enery_top = jets_energy + leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

    #                     px_w = leps_px + neutrino_px
    #                     py_w = leps_py + neutrino_py
    #                     pz_w = leps_pz + neutrino_pz
    #                     energy_w = leps_energy + neutrino_energy #(neutrino_px**2 + neutrino_py**2 + neutrino_pz**2)**0.5

    #                     # if topmasses[f"{nneutri}_lep_decays"].get(f"top_{i}") is None:
    #                     #     topmasses[f"{nneutri}_lep_decays"][f"top_{i}"] = (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5
    #                     # else:
    #                     #     topmasses[f"{nneutri}_lep_decays"][f"top_{i}"] = np.concatenate((topmasses[f"{nneutri}_lep_decays"][f"top_{i}"], (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5), axis=-1)
    #                     # if wmasses[f"{nneutri}_lep_decays"].get(f"w_{i}") is None:
    #                     #     wmasses[f"{nneutri}_lep_decays"][f"w_{i}"] = (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5
    #                     # else:
    #                     #     wmasses[f"{nneutri}_lep_decays"][f"w_{i}"] = np.concatenate((wmasses[f"{nneutri}_lep_decays"][f"w_{i}"], (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5), axis=-1)
    #                     if topmasses[f"{n_tot}_lep_decays"].get(f"top_{i}") is None:
    #                         topmasses[f"{n_tot}_lep_decays"][f"top_{i}"] = (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5
    #                     else:
    #                         topmasses[f"{n_tot}_lep_decays"][f"top_{i}"] = np.concatenate((topmasses[f"{n_tot}_lep_decays"][f"top_{i}"], (enery_top**2 - px_top**2 - py_top**2 - pz_top**2)**0.5), axis=-1)
    #                     if wmasses[f"{n_tot}_lep_decays"].get(f"w_{i}") is None:
    #                         wmasses[f"{n_tot}_lep_decays"][f"w_{i}"] = (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5
    #                     else:
    #                         wmasses[f"{n_tot}_lep_decays"][f"w_{i}"] = np.concatenate((wmasses[f"{n_tot}_lep_decays"][f"w_{i}"], (energy_w**2 - px_w**2 - py_w**2 - pz_w**2)**0.5), axis=-1)
    #     return topmasses, wmasses
    
    def reco_truth_matching(self, leps_truth, leps_reco):
        leps_truth["type"][np.abs(leps_truth["type"]) == 11] = 0.
        leps_truth["type"][np.abs(leps_truth["type"]) == 13] = 1.
        leps_reco["type"][np.abs(leps_reco["type"]) == 11] = 0.
        leps_reco["type"][np.abs(leps_reco["type"]) == 13] = 1.
        for i in range(len(leps_reco)):
            pairs = []
            DeltaR = np.ma.array(CalcDeltaR.outer(np.array(leps_truth[i])[["eta", "phi", "type"]], np.array(leps_reco[i])[["eta", "phi", "type"]]))
            # DeltaR = np.ma.array(CalcDeltaR.outer(np.array(leps_truth[i])[["eta", "phi", "charge", "type"]], np.array(leps_reco[i])[["eta", "phi", "charge", "type"]]))
            DeltaR[DeltaR == 999.] = np.ma.masked
            pairs = find_mins(DeltaR, pairs)
            if len(pairs) > 0:
                leps_reco[i]["TopIndex"][pairs[:,0]] = leps_truth[i]["TopIndex"][pairs[:,1]]
        return leps_reco

def get_ind(arg, dim=4):
    x_arg = arg % dim
    y_arg = arg // dim
    return x_arg, y_arg

def find_mins(DeltaR, pairs):
    if np.all(DeltaR.mask):
        return np.array(pairs)
    mins = int(np.argmin(DeltaR))
    reco_ind, truth_ind = get_ind(mins, 4)
    DeltaR[:, reco_ind] = 999. 
    DeltaR[truth_ind,:] = 999.
    DeltaR[DeltaR == 999.] = np.ma.masked
    pairs.append([reco_ind, truth_ind])
    return find_mins(DeltaR, pairs)


if __name__ == "__main__":
    # plotter = Plotter(data_files_true, model_files_true, model_dir_true)
    # plotter = Plotter(data_files_reco_mc20, model_files_reco_mc20, model_dir_pordered_mc20_regrad) # plot_zprime) #, scaling_all_ordered)
    # plotter = Plotter(data_files_reco_mc20_drop4, model_files_reco_mc20_drop4, model_dir_pordered_mc20_drop4_regrad)
    # plotter = Plotter(data_files_reco_mc20, model_files_reco_mc20_onlydilep, model_dir_pordered_mc20_onlydilep_regrad)
    # plotter = Plotter(data_files_reco_mc20_nojetcut, model_files_reco_mc20_nojetcut, model_dir_nojetcut_mc20_reqgrad)
    # plotter = Plotter(data_files_reco_mc20_zprime, model_files_reco_mc20_zprime, model_dir_nojetcut_zprime)
    # plotter = Plotter(data_files_reco_mc20_nojetcut, model_files_reco_mc20_nojetcut_only2, model_dir_nojetcut_mc20_only2)
    plotter = Plotter(data_files_mc20_stat, model_files_mc20_stat, model_dir_mc20_stat)

    plotter.Run()
    # plotter.plot_inputs()
    # plotter.plot_masses() 
    plotter.plot_neutrino_quantities()
    plotter.plot_neutrino_quantities_2D()
    # plotter.plot_neutrino_quantities_per_event()