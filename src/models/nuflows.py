from pathlib import Path
import matplotlib.pyplot as plt
from functools import partial
from typing import Mapping
import wandb
import torch as T
import numpy as np
import PIL.Image
import h5py

import pytorch_lightning as pl
from nflows import flows, distributions

from mattstools.mattstools.bayesian import contains_bayesian_layers, prior_loss
from mattstools.mattstools.modules import DeepSet, DenseNetwork, IterativeNormLayer
from mattstools.mattstools.flows.transforms import stacked_norm_flow
from mattstools.mattstools.torch_utils import get_sched, to_np

from src.models.utils import rot_scal_matrix
from src.physics import Mom4Vec

class NeutrinoFlow(pl.LightningModule):
    """A conditional flow for neutrino momentum estimation"""

    def __init__(
        self,
        *,
        dims: list,
        embed_conf: Mapping,
        deepset_conf: Mapping,
        flow_conf: Mapping,
        sched_conf: Mapping,
        optimizer: partial,
        prior_weight: float = 1e-5
    ) -> None:
        """
        Args:
            dim: List of the dimensions of the data used in the flow
                [misc, met, leptons, jets, nu]
            embed_conf: Context embedding network configuraion.
            deepset_conf: DeepSet configuraion.
            flow_conf: Invertible neural network configuration.
            prior_weight: Weight for the bayesian loss term
            sched_conf: Config for the scheduler
            optimizer: Partially initialised optimizer
            prior_weight: Weight for the bayesian prior, only if bayesian
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        # Split the input dimension into its component parts
        self.misc_dim, self.met_dim, self.lep_dim, self.jet_dim, self.nu_dim = dims

        # Initialise the individual normalisation layers
        self.misc_normaliser = IterativeNormLayer(self.misc_dim)
        self.met_normaliser = IterativeNormLayer(self.met_dim)
        self.lep_normaliser = IterativeNormLayer(self.lep_dim)
        self.jet_normaliser = IterativeNormLayer(self.jet_dim)
        self.nu_normaliser = IterativeNormLayer(self.nu_dim)

        # Initialise the deep set
        self.jet_deepset = DeepSet(
            inpt_dim=self.jet_dim,
            ctxt_dim=self.misc_dim + self.met_dim + self.lep_dim,
            **deepset_conf,
        )

        # Initialise the context embedding network
        self.embed_net = DenseNetwork(
            inpt_dim=self.misc_dim
            + self.met_dim
            + self.lep_dim
            + self.jet_deepset.outp_dim,
            **embed_conf,
        )

        # Save the flow: a combination of the inn and a gaussian
        self.flow = flows.Flow(
            stacked_norm_flow(
                xz_dim=self.nu_dim, ctxt_dim=self.embed_net.outp_dim, **flow_conf
            ),
            distributions.StandardNormal([self.nu_dim]),
        )

        # Check to see if the network has any bayesian layers
        self.do_bayesian = contains_bayesian_layers(self)


    def on_fit_start(self, *_args) -> None:
        """Function to run at the start of training"""

        # Define the metrics for wandb (otherwise the min wont be stored!)
        if wandb.run is not None:
            wandb.define_metric("train/nll", summary="min")
            wandb.define_metric("train/prior", summary="min")
            wandb.define_metric("train/total_loss", summary="min")
            wandb.define_metric("valid/nll", summary="min")
            wandb.define_metric("valid/prior", summary="min")
            wandb.define_metric("valid/total_loss", summary="min")

    def _get_flow_tensors(self, sample: tuple) -> tuple:
        """Combines the sample unpacking with the FF components of the network
        - This is a common step needed for generation, inference, loss calculation etc
        """

        # Unpack the sample (let it fail naturally if the lengths dont match)
        if len(sample) == 4:
            misc, met, lep, jet = sample
            nu = None
        else:
            misc, met, lep, jet, nu = sample

        # Make a mask for the input jets
        jet_mask = ~T.all(jet == 0, dim=-1)

        # Pass the inputs through the normalisation layers
        misc = self.misc_normaliser(misc)
        met = self.met_normaliser(met)
        lep = self.lep_normaliser(lep)
        jet = self.jet_normaliser(jet, jet_mask)
        if nu is not None:
            nu = self.nu_normaliser(nu)

        # Pass the jet tensor through the deep set
        jet = self.jet_deepset(
            inpt=jet,
            mask=jet_mask,
            ctxt=T.cat([misc, met, lep], dim=-1),
        )

        # Combine all inputs and pass through the embedding network
        ctxt = self.embed_net(T.cat([misc, met, lep, jet], dim=-1))

        # Return the context and the neutrino target
        return ctxt, nu

    def _shared_step(self, sample: tuple) -> T.Tensor:
        """Combination of the get_flow_tensors and log_prob methods to allow the
        forward hooks used by other packages to be activated during training
        """
        ctxt, neut = self._get_flow_tensors(sample)
        log_lik = -self.flow.log_prob(neut, context=ctxt).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        total_loss = log_lik + self.hparams.prior_weight * prior
        return log_lik, prior, total_loss

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik, prior, total_loss = self._shared_step(batch)
        self.log("train/nll", log_lik)
        self.log("train/prior", prior)
        self.log("train/total_loss", total_loss)
        return total_loss

    def validation_step(self, batch: tuple, batch_idx: int) -> T.Tensor:
        log_lik, prior, total_loss = self._shared_step(batch)
        self.log("valid/nll", log_lik)
        self.log("valid/prior", prior)
        self.log("valid/total_loss", total_loss)

        return total_loss

    def generate(self, batch: tuple, n_points: int = 1) -> T.Tensor:
        """Generate points in the X space by sampling from the latent"""
        ctxt, _ = self._get_flow_tensors(batch)
        generated = self.flow.sample(n_points, context=ctxt).squeeze()
        generated = self.nu_normaliser.reverse(generated)
        return generated

    def sample_and_log_prob(self, batch: tuple, n_points: int = 100) -> tuple:
        """Generate many points per sample and return all with their log likelihoods"""
        ctxt, _ = self._get_flow_tensors(batch)
        return self.flow.sample_and_log_prob(n_points, ctxt)

    def get_mode(self, sample, n_points=100) -> T.Tensor:
        """Generate points, then select the one with the most likely value in the
        reconstruction space
        """
        gen, log_like = self.sample_and_log_prob(sample, n_points=n_points)
        return gen[T.arange(len(gen)), log_like.argmax(dim=-1)]

    def get_latents(self, sample) -> T.Tensor:
        """Get the latent space embeddings given neutrino and context information"""
        ctxt, neut = self._get_flow_tensors(sample)
        return self.flow.transform_to_noise(neut, context=ctxt)

    def configure_optimizers(self) -> dict:
        """Configure the optimisers and learning rate sheduler for this model"""

        # Finish initialising the partialy created methods
        opt = self.hparams.optimizer(params=self.parameters())

        # Use mattstools to initialise the scheduler (cyclic-epoch sync)
        sched = get_sched(
            self.hparams.sched_conf.mattstools,
            opt,
            steps_per_epoch=len(self.trainer.datamodule.train_dataloader()),
            max_epochs=self.trainer.max_epochs,
        )

        # Return the dict for the lightning trainer
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, **self.hparams.sched_conf.lightning},
        }

    def predict_step(self, batch: tuple, _batch_idx: int) -> None:
        """Single prediction step which generates a batch of samples"""
        return self.generate(batch)

# class GraphNeutrinoFlow(pl.LightningModule):
#     """A conditional flow for neutrino momentum estimation
#     """

#     def __init__(
#         self,
#         *
#         xz_dim: int,
#         ctxt_dim: list,
#         embd_kwargs: dict,
#         gnn_kwargs: dict,
#         flow_kwargs: dict,
#     ) -> None:
#         """
#         Args:
#             xz_dim: Dimension of the data and latent space for the flow
#             ctxt_dim: List containins the shapes for the context information
#                 [misc, met, leptons, jets]
#             embd_kwargs: Kwargs for the embedding network for the object types
#             gnn_kwargs: Kwargs for setting up the gnn
#             flow_kwargs: Kwargs for setting up the flow
#         """
#         super().__init__()
#         self.save_hyperparameters()

#         # Split the input dimension into its component parts
#         self.misc_dim = self.ctxt_dim[0]
#         self.met_dim = self.ctxt_dim[1]
#         self.lep_dim = self.ctxt_dim[2]
#         self.jet_dim = self.ctxt_dim[3]

#         # Declare the upcoming metrics for wandb
#         define_wandb_metrics(
#             "train/loss",
#             "train/log_liklihood",
#             "train/prior",
#             "val/loss",
#             "val/log_liklihood",
#             "val/prior",
#         )

#         # Initialise the embedding networks for each of the objects (met, lep, jets)
#         self.met_embed_net = DenseNetwork(inpt_dim=self.met_dim, **embd_kwargs)
#         self.lep_embed_net = DenseNetwork(inpt_dim=self.lep_dim, **embd_kwargs)

#         # Initialise the graph network that mixes the information together
#         self.gnn = GraphNeuralNetwork(
#             inpt_dim=[self.jet_embed_net, 0, self.misc_dim], **gnn_kwargs
#         )

#         # Save the flow object, a combination of the inn and a gaussian
#         self.flow = flows.Flow(
#             stacked_norm_flow(
#                 xz_dim=xz_dim,
#                 ctxt_dim=self.gnn.outp_dim[-1],
#                 **flow_kwargs
#             ),
#             distributions.StandardNormal([xz_dim]),
#         )

#         # Check to see if the network has any bayesian layers
#         self.do_bayesian = contains_bayesian_layers(self)


# def get_flow_tensors(self, sample):
#     """Given a sample (including the target), get the contextual and target tensors
#     for the the normalising flow
#     - called for forward passes
#     - includes passing the jets through the deep set
#     """

#     # Unpack the sample
#     met, lep, misc, jets, neut = sample

#     # Pass the data through a conditional deep set
#     jets = self.jet_ds(
#         tensor=jets,
#         mask=jets[..., 0] != -T.inf,
#         ctxt=T.cat([met, lep, misc], dim=-1),
#     )
#     ctxt = T.cat([met, lep, misc, jets], dim=-1)

#     # Pass through the embedding network
#     ctxt = self.embd_net(ctxt)

#     # Return the context AND the target
#     return ctxt, neut

# def forward(self, sample: tuple):
#     """Combination of the get_flow_tensors and log_prob methods to allow the
#     forward hooks used by other packages to be activated during training
#     """
#     ctxt, neut = self.get_flow_tensors(sample)
#     log_lik = -self.flow.log_prob(neut, context=ctxt)
#     return log_lik

# def get_losses(self, sample: tuple, _batch_idx: int, _epoch_num: int) -> dict:
#     """For this model there is only one loss and that is the log probability"""
#     log_lik = self.forward(sample).mean()
#     prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
#     return {
#         "log_liklihood": log_lik,
#         "prior": prior,
#         "total": log_lik + self.prior_weight * prior,
#     }

# def generate(self, sample, n_points=1) -> T.Tensor:
#     """Generate points in the X space by sampling from the latent"""
#     ctxt, _ = self.get_flow_tensors(sample)
#     generated = self.flow.sample(n_points, context=ctxt).squeeze()
#     return generated

# def sample_and_log_prob(self, sample, n_points=100) -> T.Tensor:
#     """Generate many points per sample and return all with their log likelihoods"""
#     ctxt, _ = self.get_flow_tensors(sample)
#     return self.flow.sample_and_log_prob(n_points, ctxt)

# def get_mode(self, sample, n_points=100) -> T.Tensor:
#     """Generate points, then select the one with the most likely value in the
#     reconstruction space
#     """
#     gen, log_like = self.sample_and_log_prob(sample, n_points=n_points)
#     return gen[T.arange(len(gen)), log_like.argmax(dim=-1)]

# def get_latents(self, sample):
#     """Get the latent space embeddings given neutrino and context information"""
#     ctxt, neut = self.get_flow_tensors(sample)
#     return self.flow.transform_to_noise(neut, context=ctxt)

# def on_train_start(self, epoch_num: int):
#     """Use wandb to log the parameters of the first layer as a histogram"""
#     if wandb.run is None:
#         return

#     # Log the distribution of weights in the first linear or bayesian linear
#     for b in base_modules(self):
#         if isinstance(b, (nn.Linear, BayesianLinear)):
#             wandb.log(
#                 {"layer_weights": wandb.Histogram(to_np(b.weight.data.flatten()))},
#                 commit=False,
#             )
#             break
