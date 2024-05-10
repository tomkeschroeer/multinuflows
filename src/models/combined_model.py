import pytorch_lightning as pl
import torch as T
from torch.nn import ModuleList
from copy import deepcopy

class CombinedModel(pl.LightningModule):
    def __init__(self, models) -> None:
        super().__init__()
        self.models = ModuleList()
        for model in models:
            self.models.append(model)
    def predict_step(self, batch: tuple, _batch_idx: int) -> None:
        """Single prediction step which add generates samples to the buffer."""
        inputs, targets = batch
        gen_nus = {}
        log_probs = {}
        for length in range(0,len(self.models)):
            inputs_masked = deepcopy(inputs)
            gen_nus[f"n_neutrinos_{length}"] = {}
            lep_mask = (inputs_masked["leptons"][0] != 0)
            lep_mask = T.any(lep_mask, dim=-1)
            mask = (lep_mask.sum(axis=-1) == length+1)
            for key, value in inputs_masked.items():
                if isinstance(value, list):
                    inputs_masked[key] = (value[0][mask], value[1][mask])
                else:
                    inputs_masked[key] = value[mask]
            if len(inputs_masked["leptons"][0]) == 0:
                continue
            out_dict = self.models[length].sample(inputs_masked)
            for i in range(length+1):
                gen_nus[f"n_neutrinos_{length}"][f"neutrino_{i}"] = out_dict[f"neutrino_{i}"]
            log_probs[f"n_neutrinos_{length}"] = out_dict["log_probs"]
        return {"gen_nu": gen_nus, "log_prob": log_probs}
