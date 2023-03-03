from functools import partial
from typing import Mapping

import numpy as np
import pytorch_lightning as pl
import torch as T
import wandb
from nflows import distributions, flows

from mattstools.mattstools.bayesian import contains_bayesian_layers, prior_loss
from mattstools.mattstools.flows.transforms import stacked_norm_flow
from mattstools.mattstools.modules import DeepSet, DenseNetwork, IterativeNormLayer
from mattstools.mattstools.torch_utils import get_sched


class NeutrinoFlow(pl.LightningModule):
    """A conditional flow for neutrino momentum estimation."""

    def __init__(
        self,
        *,
        data_dims: list,
        embed_conf: Mapping,
        deepset_conf: Mapping,
        flow_conf: Mapping,
        sched_conf: Mapping,
        optimizer: partial,
        prior_weight: float = 1e-5
    ) -> None:
        """
        Args:
            dim: List of the dimensions of the data used in this model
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
        self.misc_dim, self.met_dim, self.lep_dim, self.jet_dim, self.nu_dim = data_dims

        # The misc and met dimensions need to be converted to intergers
        self.misc_dim = self.misc_dim[0]
        self.met_dim = self.met_dim[0]

        # The number of leptons, jets and neutrinos used in this model
        self.n_nu = self.nu_dim[0]
        self.n_lep = self.lep_dim[0]
        self.n_jets = self.jet_dim[0]

        # The dimensions of the flattened tensors for leps and nus
        # This is needed as the flow package requires them to be a specific type
        self.nu_flat_dim = int(np.prod(self.nu_dim))
        self.lep_flat_dim = int(np.prod(self.lep_dim))

        # Initialise the individual normalisation layers
        self.misc_normaliser = IterativeNormLayer(self.misc_dim)
        self.met_normaliser = IterativeNormLayer(self.met_dim)
        self.lep_normaliser = IterativeNormLayer(self.lep_dim, extra_dims=0)
        self.jet_normaliser = IterativeNormLayer(self.jet_dim[-1])  # Will be masked
        self.nu_normaliser = IterativeNormLayer(self.nu_dim, extra_dims=0)

        # Initialise the deep set
        self.jet_deepset = DeepSet(
            inpt_dim=self.jet_dim[-1],
            ctxt_dim=self.misc_dim + self.met_dim + self.lep_flat_dim,
            **deepset_conf,
        )

        # Initialise the context embedding network
        self.embed_net = DenseNetwork(
            inpt_dim=self.misc_dim
            + self.met_dim
            + np.prod(self.lep_dim)
            + self.jet_deepset.outp_dim,
            **embed_conf,
        )

        # Save the flow: a combination of the inn and a gaussian
        self.flow = flows.Flow(
            stacked_norm_flow(
                xz_dim=self.nu_flat_dim, ctxt_dim=self.embed_net.outp_dim, **flow_conf
            ),
            distributions.StandardNormal([np.prod(self.nu_dim)]),
        )

        # Check to see if the network has any bayesian layers
        self.do_bayesian = contains_bayesian_layers(self)

    def on_fit_start(self, *_args) -> None:
        """Function to run at the start of training."""

        # Define the metrics for wandb (otherwise the min wont be stored!)
        if wandb.run is not None:
            wandb.define_metric("train/log_lik", summary="max")
            wandb.define_metric("train/prior", summary="min")
            wandb.define_metric("train/total_loss", summary="min")
            wandb.define_metric("valid/log_lik", summary="max")
            wandb.define_metric("valid/prior", summary="min")
            wandb.define_metric("valid/total_loss", summary="min")

    def get_flow_ctxt(
        self, misc: T.Tensor, met: T.Tensor, lep: T.Tensor, jet: T.Tensor
    ) -> tuple:
        """Gets the context tensor for the flow using the FF components of the
        net."""

        # Make a mask for the input jets based on zero padding
        jet_mask = ~T.all(jet == 0, dim=-1)

        # Pass the inputs through the normalisation layers
        misc = self.misc_normaliser(misc)
        met = self.met_normaliser(met)
        lep = self.lep_normaliser(lep)
        jet = self.jet_normaliser(jet, jet_mask)

        # Pass the jet tensor through the deep set
        jet = self.jet_deepset(
            inpt=jet,
            mask=jet_mask,
            ctxt=T.cat([misc, met, lep], dim=-1),
        )

        # Combine all inputs and pass through the embedding network
        return self.embed_net(T.cat([misc, met, lep, jet], dim=-1))

    def _shared_step(self, sample: tuple) -> T.Tensor:
        """Combination of the get_flow_tensors and log_prob methods to allow
        the forward hooks used by other packages to be activated during
        training."""
        misc, met, lep, jet, nu = sample
        ctxt, neut = self.get_flow_ctxt(misc, met, lep, jet)
        nu = self.nu_normaliser(nu)
        log_lik = self.flow.log_prob(neut, context=ctxt).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        total_loss = -log_lik + self.hparams.prior_weight * prior

        return log_lik, prior, total_loss

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik, prior, total_loss = self._shared_step(batch)
        self.log("train/log_lik", log_lik)
        self.log("train/prior", prior)
        self.log("train/total_loss", total_loss)
        return total_loss

    def validation_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik, prior, total_loss = self._shared_step(batch)
        self.log("valid/log_lik", log_lik)
        self.log("valid/prior", prior)
        self.log("valid/total_loss", total_loss)
        return total_loss

    def predict_step(self, batch: tuple, _batch_idx: int) -> None:
        """Single prediction step which generates a batch of samples."""
        return self.sample_and_log_prob(batch)

    def generate(self, inputs: tuple, n_points: int = 1) -> T.Tensor:
        """Generate points in the X space by sampling from the latent."""
        ctxt = self.get_flow_ctxt(*inputs)
        gen_nu = self.flow.sample(n_points, context=ctxt)
        gen_nu = self.nu_normaliser.reverse(gen_nu.squeeze())
        return gen_nu

    def sample_and_log_prob(self, inputs: tuple, n_points: int = 256) -> tuple:
        """Generate many points per sample and return all with their log
        likelihoods."""
        ctxt = self.get_flow_ctxt(*inputs)
        gen_nu, log_probs = self.flow.sample_and_log_prob(n_points, ctxt)
        gen_nu = self.nu_normaliser.reverse(gen_nu.squeeze())
        return gen_nu, log_probs

    def get_mode(self, inputs: tuple, n_points: int = 256) -> T.Tensor:
        """Generate points, then select the one with the most likely value in
        the reconstruction space."""
        gen_nu, log_like = self.sample_and_log_prob(inputs, n_points=n_points)
        return gen_nu[T.arange(len(gen_nu)), log_like.argmax(dim=-1)]

    def get_latents(self, sample: tuple) -> T.Tensor:
        """Get the latent space embeddings given neutrino and context
        information."""
        misc, met, lep, jet, nu = sample
        ctxt = self.get_flow_ctxt(misc, met, lep, jet)
        nu = self.nu_normaliser(nu)
        return self.flow.transform_to_noise(nu, context=ctxt)

    def configure_optimizers(self) -> dict:
        """Configure the optimisers and learning rate sheduler for this
        model."""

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
