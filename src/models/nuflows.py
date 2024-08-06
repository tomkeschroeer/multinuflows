import yaml
from functools import partial
from typing import Any

import pytorch_lightning as pl
import torch as T
import wandb
import numpy as np

from mltools.mltools.flows import rqs_flow
from mltools.mltools.lightning_utils import standard_optim_sched
from mltools.mltools.mlp import MLP
from mltools.mltools.modules import IterativeNormLayer
from mltools.mltools.transformers import TransformerVectorEncoder


class NuFlows(pl.LightningModule):
    """Transformer based conditional normalising flow for neutrino unfolding."""

    def __init__(
        self,
        *,
        input_dimensions: dict,
        target_dimensions: dict,
        embed_config: dict,
        transformer_config: dict,
        flow_config: dict,
        sched_config: dict,
        optimizer: partial,
    ) -> None:
        """
        Parameters
        ----------
        input_dimensions : dict
            Dictionary containing the names and dimensions of each of the inputs
        target_dimensions : dict
            Dictionary containing the names and dimensions of each of the targets
        embed_config : dict
            Configuration dictionary for the embedding networks
        transformer_config : dict
            Configuration dictionary for the transformer
        flow_config : dict
            Configuration dictionary for the conditional normalising flow
        sched_config : dict
            Configuration dictionary for the learning rate scheduler
        optimizer : partial
            Partially initialised optimizer for the model
        """
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.input_dimensions = input_dimensions
        self.target_dimensions = target_dimensions

        # Initialise the transformer vector encoder
        self.transformer = TransformerVectorEncoder(**transformer_config)
        dim = self.transformer.dim

        # Record the input dimensions and initialise an embedding network for each
        for key, inpt_dim in input_dimensions.items():
            setattr(self, key + "_norm", IterativeNormLayer(inpt_dim))
            setattr(self, key + "_mlp", MLP(inpt_dim, outp_dim=dim, **embed_config))

        # Create the normalisation layer for the targets
        self.flows = T.nn.ModuleList([])
        self.target_norms = T.nn.ModuleList([])
        # target_dim = sum(target_dimensions.values())
        self.N_neutr = 4
        for flow_n in range(self.N_neutr):
            target_dim = sum(target_dimensions[f"flow_{flow_n}"].values())
            self.target_norms.append(IterativeNormLayer(target_dim))

            # Initialise the normalising flow
            self.flows.append(rqs_flow(xz_dim=target_dim, ctxt_dim=dim, **flow_config))

    def get_context(self, inputs: dict) -> T.Tensor:
        """Pass the inputs through the transformer context extractor.

        Parameters
        ----------
        inputs : dict
            Dictionary of inputs to the model. Each entry must contain a tuple.
            The first element of the tuple is the tensor of values of shape
            (batch x N x D) where N is the multiplicity of that type.
            The second element is a boolean mask of shape (batch x N) to allow
            for padding.
        """

        # Loop through each of the inputs
        embeddings = []
        all_mask = []
        for key, inpt in inputs.items():
            # Check if a mask was provided or create one
            if isinstance(inpt, tuple | list):
                inpt, mask = inpt
            else:
                mask = None

            # Check that the input has a multiplicity dimension
            if inpt.ndim == 2:
                inpt = inpt.unsqueeze(1)

            if mask is None:
                mask = T.ones(inpt.shape[:2], device=self.device, dtype=bool)

            # Skip if the mask is all zeros
            if mask.sum() == 0:
                continue

            # Pass through the normalisation and embedding layers
            normed = getattr(self, key + "_norm")(inpt, mask)
            embedded = getattr(self, key + "_mlp")(normed)

            # Stack the embeddings and masks together
            embeddings.append(embedded)
            all_mask.append(mask)

        # Concatenate all the embeddings together
        embeddings = T.cat(embeddings, dim=1)
        all_mask = T.cat(all_mask, dim=1)
        # Pass the combined tensor through the transformer and return
        return self.transformer(embeddings, kv_mask=all_mask)

    def get_targets(self, targets: dict, targ_dim) -> T.Tensor:
        """Unpack the target dictionary as a single tensor."""
        return self.target_norms[targ_dim-1](T.cat(tuple(list(targets.values())[:targ_dim]), dim=-1))

    def pack_outputs(self, outputs: T.Tensor, ndim) -> dict:
        """Pack the targets of the flow into a dictionary."""
        output_dict = {}
        for key, dim in self.target_dimensions[f"flow_{ndim}"].items():
            output_dict[key] = outputs[..., :dim]
            outputs = outputs[..., dim:]
        return output_dict

    def on_fit_start(self, *_args) -> None:
        """Function to run at the start of training."""

        # Define the metrics for wandb (otherwise the min wont be stored!)
        if wandb.run is not None:
            wandb.define_metric("train/total_loss", summary="min")
            wandb.define_metric("valid/total_loss", summary="min")

    def _shared_step(self, sample: tuple) -> T.Tensor:
        """Shared step for training and validation."""

        # Unpack the sample
        inputs, targets, _, n_neutrinos = sample

        # Get the context and the flattened targets
        ctxt = self.get_context(inputs)
        # Pass through the flow and get the log likelihood loss
        flow_loss = 0
        for i in range(1, self.N_neutr+1):
            n_neu_mask = n_neutrinos == i
            if sum(n_neu_mask) != 0:
                targets_masked = {k: v[n_neu_mask] for k, v in zip(list(targets.keys())[:i], list(targets.values())[:i])}
                targ_n = self.get_targets(targets_masked, i)
                flow_loss_i = self.flows[i-1].forward_kld(targ_n[...,:sum(self.target_dimensions[f"flow_{i-1}"].values())], context=ctxt[n_neu_mask])
                flow_loss = flow_loss + flow_loss_i
        self.log(f"train/flow_loss_{i}", flow_loss_i)
        return flow_loss

    def sample(self, inputs: dict, n_neutrinos, evtNum, samples_per_event: int = 256) -> dict:
        """Generate many points per sample."""

        # Get the context from the event feature extractor
        ctxt = self.get_context(inputs)
        # Repeat the context for how many samples per event
        ctxt = ctxt.repeat_interleave(samples_per_event, dim=0)
        out_dict = {}
        # Sample from the flow, undo normalisation and reshape
        for i in range(1, self.N_neutr + 1):
            n_neu_mask = n_neutrinos == i
            if sum(n_neu_mask) != 0:
                evtNum_masked = evtNum[n_neu_mask]
                n_neu_mask = n_neu_mask.repeat_interleave(samples_per_event, dim=0)
                ctxt_masked = ctxt[n_neu_mask]
                sampled, log_probs = self.flows[i-1].sample(ctxt_masked.shape[0], ctxt_masked)
                sampled = self.target_norms[i-1].reverse(sampled)
                sampled = sampled.view(-1, samples_per_event, sampled.shape[-1])
                log_probs = log_probs.view(-1, samples_per_event)

                # Pack the targets into a dict and return
                out_dict[f"n_neutrinos_{i-1}"] = self.pack_outputs(sampled, i-1)
                out_dict[f"n_neutrinos_{i-1}"]["evtNum"] = evtNum_masked
                out_dict[f"n_neutrinos_{i-1}"]["log_probs"] = log_probs
        return out_dict

    def forward(self, *args) -> Any:
        """Alias for sample required for onnx export that assumes order."""
        input_dict = {k: v for k, v in zip(self.input_dimensions.keys(), args)}
        sample_dict = self.sample(input_dict)
        return tuple(sample_dict.values())

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        flow_loss = self._shared_step(batch)
        self.log("train/total_loss", flow_loss)
        return flow_loss

    def validation_step(self, batch: tuple, batch_idx: int) -> T.Tensor:
        flow_loss = self._shared_step(batch)
        self.log("valid/total_loss", flow_loss)
        return flow_loss

    def predict_step(self, batch: tuple, _batch_idx: int) -> dict:
        """Single prediction step which add generates samples."""
        inputs, targets, n_neutrinos, _, evtNumber = batch
        return self.sample(inputs, n_neutrinos, evtNumber)

    def configure_optimizers(self) -> dict:
        return standard_optim_sched(self)
