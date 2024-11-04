import yaml
from functools import partial
from typing import Any

import pytorch_lightning as pl
import torch as T
import wandb
from mltools.mltools.flows import rqs_flow
from mltools.mltools.lightning_utils import simple_optim_sched
from mltools.mltools.mlp import MLP
from mltools.mltools.modules import IterativeNormLayer
from mltools.mltools.transformers import TransformerVectorEncoder


class NuFlows(pl.LightningModule):
    """Transformer based conditional normalising flow for neutrino unfolding."""

    def __init__(
        self,
        *,
        N_flows: int,
        input_dimensions: dict,
        target_dimensions: dict,
        embed_config: dict,
        transformer_config: dict,
        flow_config: dict,
        scheduler: partial,
        optimizer: partial,
    ) -> None:
        """Parameters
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
        dim = self.transformer.inpt_dim

        # Record the input dimensions and initialise an embedding network for each
        for key, inpt_dim in input_dimensions.items():
            setattr(self, key + "_norm", IterativeNormLayer(inpt_dim))
            setattr(self, key + "_mlp", MLP(inpt_dim, outp_dim=dim, **embed_config))

        # Create the normalisation layer for the targets
        self.flows = T.nn.ModuleList([])
        self.target_norms = T.nn.ModuleList([])
        self.stopping = []
        # target_dim = sum(target_dimensions.values())
        self.N_neutr = range(N_flows) if isinstance(N_flows, int) else N_flows #4
        # self.target_norms.append(None)
        # self.flows.append(None)
        for flow_n in self.N_neutr:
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
        for key, sample in inputs.items():
            # Check if a mask was provided or create one
            inpt, mask = sample if isinstance(sample, tuple | list) else (sample, None)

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
        return self.transformer(embeddings, mask=all_mask)

    def get_targets(self, targets: dict, targ_dim) -> T.Tensor:
        """Unpack the target dictionary as a single tensor."""
        return self.target_norms[self.N_neutr.index(targ_dim-1)](T.cat(tuple(list(targets.values())[:targ_dim]), dim=-1))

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
        inputs, targets, _, n_neutrinos, _ = sample

        # Get the context and the flattened targets
        ctxt = self.get_context(inputs)
        # Pass through the flow and get the log likelihood loss
        loss_per_flow = {}
        flow_loss = 0
        for flow in self.N_neutr:
            i = flow+1
            n_neu_mask = n_neutrinos == i
            if sum(n_neu_mask) != 0:
                targets_masked = {k: v[n_neu_mask] for k, v in zip(list(targets.keys())[:i], list(targets.values())[:i])}
                targ_n = self.get_targets(targets_masked, i)
                flow_loss_i = self.flows[self.N_neutr.index(flow)].forward_kld(targ_n[...,:sum(self.target_dimensions[f"flow_{i-1}"].values())], context=ctxt[n_neu_mask])
                loss_per_flow[f"flow_{i-1}"] = flow_loss_i
                flow_loss = flow_loss + flow_loss_i
        return flow_loss, loss_per_flow

    def sample(self, inputs: dict, n_neutrinos, evtNum, samples_per_event: int = 256) -> dict:
        """Generate many points per sample."""
        # Get the context from the event feature extractor
        ctxt = self.get_context(inputs)
        # Repeat the context for how many samples per event
        ctxt = ctxt.repeat_interleave(samples_per_event, dim=0)
        out_dict = {}
        # Sample from the flow, undo normalisation and reshape
        # for i in range(1, self.N_neutr + 1):
        for flow in self.N_neutr:
            i = flow+1
            n_neu_mask = n_neutrinos == i
            if sum(n_neu_mask) != 0:
                if i == 1:
                    keep_evt = evtNum[n_neu_mask]
                evtNum_masked = evtNum[n_neu_mask]
                n_neu_mask_rep = n_neu_mask.repeat_interleave(samples_per_event, dim=0)
                ctxt_masked = ctxt[n_neu_mask_rep]
                sampled, log_probs = self.flows[self.N_neutr.index(flow)].sample(ctxt_masked.shape[0], ctxt_masked)
                sampled = self.target_norms[self.N_neutr.index(flow)].reverse(sampled)
                sampled = sampled.view(-1, samples_per_event, sampled.shape[-1])
                log_probs = log_probs.view(-1, samples_per_event)

                # Pack the targets into a dict and return
                out_dict[f"n_neutrinos_{i-1}"] = self.pack_outputs(sampled, i-1)
                out_dict[f"n_neutrinos_{i-1}"]["evtNum"] = evtNum_masked
                out_dict[f"n_neutrinos_{i-1}"]["log_probs"] = log_probs
                for inp, val in inputs.items():
                    if inp == "leptons" or inp == "jets":
                        out_dict[f"n_neutrinos_{i-1}"][inp] =  val[0][n_neu_mask]
                    else:
                        out_dict[f"n_neutrinos_{i-1}"][inp] = val[n_neu_mask]
        return out_dict

    def forward(self, *args) -> Any:
        """Alias for sample required for onnx export that assumes order."""
        input_dict = dict(zip(self.input_dimensions.keys(), args, strict=False))
        sample_dict = self.sample(input_dict, n_neutrinos = T.tensor([1]), evtNum=T.tensor([1]))
        return tuple(sample_dict.values())

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        flow_loss, loss_per_flow = self._shared_step(batch)
        for i, loss in loss_per_flow.items():
            self.log(f"train/{i}_loss", loss)
            self.loss_per_flow = loss_per_flow
        self.log("train/total_loss", flow_loss)
        return flow_loss

    def validation_step(self, batch: tuple, batch_idx: int) -> T.Tensor:
        flow_loss, loss_per_flow = self._shared_step(batch)
        for i, loss in loss_per_flow.items():
            self.log(f"valid/{i}_loss", loss)
        self.log("valid/total_loss", flow_loss)
        return flow_loss

    def predict_step(self, batch: tuple, _batch_idx: int) -> dict:
        """Single prediction step which add generates samples."""
        inputs, targets, n_neutrinos, _, evtNumber = batch
        return self.sample(inputs, n_neutrinos, evtNumber)

    def configure_optimizers(self) -> dict:
        return simple_optim_sched(self)
