from pathlib import Path

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, pythonpath=True)


from time import process_time

import hydra
import torch as T
from omegaconf import OmegaConf

from mattstools.mattstools.torch_utils import move_dev


def time_model(model, inputs, n_reps):
    ts = process_time()
    for i in range(n_reps):
        _ = model.generate(inputs, n_points=1)
    te = process_time() - ts
    return te / n_reps * 1000


# Define the model to load and time
model_path = (
    "/home/users/l/leighm/scratch/Saved_Networks/NuFlows/nu_flows/transformer_pythia/"
)
checkpoint = "last-v1.ckpt"

# Load the original config
model_path = Path(model_path)
cfg = OmegaConf.load(model_path / "full_config.yaml")
n_reps = 100

# Load the checkpoint using the model class
model = hydra.utils.get_class(cfg.model._target_)
model = model.load_from_checkpoint(model_path / "checkpoints" / checkpoint)

# Load some dummy data for the model
misc = T.randn(1, 2)
met = T.randn(1, 2)
lep = T.randn(1, 2, 6)
jet = T.randn(1, 10, 5)
inputs = (misc, met, lep, jet)

# Run the timings for the model using a cpu
model.to("cpu")
time_model(model, inputs, n_reps)
t = time_model(model, inputs, n_reps)
print(f"cpu: single = {t:.3e} [ms / event]")

# Run the timings for the model using a gpu
model.to("cuda")
inputs = move_dev(inputs, model.device)
time_model(model, inputs, n_reps)
t = time_model(model, inputs, n_reps)
print(f"gpu: single = {t:.3e} [ms / event]")

# Create a big batch of data and run the timings
misc = T.randn(1000, 2)
met = T.randn(1000, 2)
lep = T.randn(1000, 2, 6)
jet = T.randn(1000, 10, 5)
inputs = (misc, met, lep, jet)
inputs = move_dev(inputs, model.device)
time_model(model, inputs, n_reps)
t = time_model(model, inputs, n_reps)
print(f"gpu: batch  = {t/1000:.3e} [ms / event]")
