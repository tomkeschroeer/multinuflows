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

from mattstools.bayesian import contains_bayesian_layers, prior_loss
from mattstools.modules import DeepSet, DenseNetwork, IterativeNormLayer
from mattstools.flows.transforms import stacked_norm_flow
from mattstools.torch_utils import get_sched, to_np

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
        """
        super().__init__()
        self.save_hyperparameters()
        self.prior_weight = prior_weight

        # Split the input dimension into its component parts
        self.misc_dim, self.met_dim, self.lep_dim, self.jet_dim, self.nu_dim = dims

        # Initialise the individual normalisation layers
        self.misc_normaliser = IterativeNormLayer(self.misc_dim)
        self.met_normaliser = IterativeNormLayer(self.met_dim)
        self.lep_normaliser = IterativeNormLayer(self.lep_dim)
        self.jet_normaliser = IterativeNormLayer(self.jet_dim, extra_dims=0)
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
        self.export_dir = "."  # The directory to save the generated samples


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

        ## Return the context and the neutrino target
        return ctxt, nu

    def on_fit_start(self, *_args) -> None:
        """Function to run at the start of training"""

        # Define the metrics for wandb (otherwise the min wont be stored!)
        if wandb.run is not None:
            wandb.define_metric("train/nll")
            wandb.define_metric("train/prior")
            wandb.define_metric("train/loss")
            wandb.define_metric("valid/nll")
            wandb.define_metric("valid/prior")
            wandb.define_metric("valid/loss")

    def _shared_step(self, sample: tuple) -> T.Tensor:
        """Combination of the get_flow_tensors and log_prob methods to allow the
        forward hooks used by other packages to be activated during training
        """
        ctxt, neut = self._get_flow_tensors(sample)
        log_lik = -self.flow.log_prob(neut, context=ctxt)
        return log_lik

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik = self._shared_step(batch).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        loss = log_lik + self.prior_weight * prior
        self.log("train/nll", log_lik)
        self.log("train/prior", prior)
        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> T.Tensor:
        log_lik = self._shared_step(batch).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        loss = log_lik + self.prior_weight * prior
        self.log("valid/nll", log_lik)
        self.log("valid/prior", prior)
        self.log("valid/loss", loss)

        # Make and sync plots using the first batch of the validation set
        if batch_idx == 0:
            self._make_plots(batch)

        return loss

    def _make_plots(self, batch: tuple) -> None:
        """Plot the transverse estimates of the neutrino"""

        path = Path("transverse_plots")
        path.mkdir(exist_ok=True)

        if wandb.run is not None:
            gen_table = wandb.Table(columns=["idx", "plot"])

        # Get the estimates for only the first 10 samples
        estimated = to_np(self.generate(batch[:10], n_points = 512))

        for i in range(10):

            # load the neutrino and met from the batch
            est_nu = estimated[i].reshape(-1, 2, 3)[..., :2]
            nu = to_np(batch[-1][i]).reshape(2, 3)[..., :2]
            met = to_np(batch[1][i])
            true_met = np.sum(nu, axis=0)

            # Get the rotation vector from the true_met
            matrix = rot_scal_matrix(true_met)

            # Apply the rotations to the inputs
            nu0 = np.matmul(nu[0], matrix)
            nu1 = np.matmul(nu[1], matrix) + nu0
            met = np.matmul(met, matrix)
            true_met = np.matmul(true_met, matrix)

            # Plot the data
            fig, ax = plt.subplots(1, 1)
            for j in range(len(est_nu)):
                est_nu0 = np.matmul(est_nu[j][0], matrix)
                est_nu1 = np.matmul(est_nu[j][1], matrix) + est_nu0
                ax.plot([0, est_nu0[0]], [0, est_nu0[1]], "g-", alpha=0.1)
                ax.plot([est_nu0[0], est_nu1[0]], [est_nu0[1], est_nu1[1]], "r-", alpha=0.1)
            ax.plot([0, 1], [0, 0], "k-")
            ax.plot([0, met[0]], [0, met[1]], "b-")
            ax.plot([0, nu0[0]], [0, nu0[1]], "g-")
            ax.plot([nu0[0], nu1[0]], [nu0[1], nu1[1]], "r-")
            ax.add_patch(plt.Circle((0, 0), 0.1, color="k"))

            # Set the
            ax.set_aspect("equal")
            fig.savefig((path / str(i)).with_suffix(".png"))
            if wandb.run is not None:
                img = PIL.Image.frombytes(
                    "RGB", fig.canvas.get_width_height(), fig.canvas.tostring_rgb()
                )
                gen_table.add_data(i, wandb.Image(img))
            plt.close(fig)

        if wandb.run is not None:
            wandb.run.log({"generated": gen_table}, commit=False)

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

    def test_step(self, batch: tuple, _batch_idx: int) -> None:
        """Single test step which generates a batch of samples"""
        return to_np(self.generate(batch))

    def test_epoch_end(self, test_outputs: list) -> None:
        """Saves the outputs from the test_step to an hdf file"""
        file_name = Path(self.export_dir, f"output.h5")
        outputs = np.vstack(test_outputs)

        tru_nu1 = Mom4Vec(dset.nu[..., 0:3], n_mom=3)
        tru_nu2 = Mom4Vec(dset.nu[..., 3:6], n_mom=3)

        nu1 = Mom4Vec(outputs[..., 0:3], n_mom=3)
        nu2 = Mom4Vec(outputs[..., 3:6], n_mom=3)

        dset = self.trainer.datamodule.train_set.dataset
        lep1 = Mom4Vec(dset.lep[..., 0:3], n_mom=3)
        lep2 = Mom4Vec(dset.lep[..., 6:9], n_mom=3)

        w1_mass = (nu1 + lep2).mass
        w2_mass = (nu2 + lep1).mass
        tru_w1_mass = (tru_nu1 + lep2).mass
        tru_w2_mass = (tru_nu2 + lep1).mass

        from mattstools.plotting import plot_multi_hists, plot_corr_heatmaps
        plot_multi_hists(
            [tru_w1_mass, tru_w2_mass, w1_mass, w2_mass],
            [r"True $W_1$", r"True $W_2$", r"Flow $W_1$", r"Flow $W_2$"],
            [r"$W$ mass [GeV]"],
            path="here.png",
            bins = np.linspace(40, 120, 100)
        )
        plot_multi_hists(
            [tru_nu1.energy, tru_nu2.energy, nu1.energy, nu2.energy],
            [r"True $\nu$", r"True $\bar \nu$", r"Flow $\nu$", r"Flow $\bar \nu$"],
            [r"$\nu$ Energy [GeV]"],
            path="here2.png",
            bins = np.linspace(0, 500, 100),
            ylim=[0, 5000]
        )
        plot_corr_heatmaps(
            np.squeeze(tru_nu1.energy),
            np.squeeze(nu1.energy),
            bins = np.linspace(0, 400, 30),
            xlabel = r"True $\nu$ Energy",
            ylabel = r"Flow $\nu$ Energy",
            path="here3.png",
        )
        plot_corr_heatmaps(
            np.squeeze(tru_nu2.energy),
            np.squeeze(nu2.energy),
            bins = np.linspace(0, 400, 30),
            xlabel = r"True $\bar \nu$ Energy",
            ylabel = r"Flow $\bar \nu$ Energy",
            path="here4.png",
        )

        with h5py.File(file_name, mode="w") as file:
            file.create_dataset("generated", data=np.vstack(test_outputs))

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

#     ## Unpack the sample
#     met, lep, misc, jets, neut = sample

#     ## Pass the data through a conditional deep set
#     jets = self.jet_ds(
#         tensor=jets,
#         mask=jets[..., 0] != -T.inf,
#         ctxt=T.cat([met, lep, misc], dim=-1),
#     )
#     ctxt = T.cat([met, lep, misc, jets], dim=-1)

#     ## Pass through the embedding network
#     ctxt = self.embd_net(ctxt)

#     ## Return the context AND the target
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

#     ## Log the distribution of weights in the first linear or bayesian linear
#     for b in base_modules(self):
#         if isinstance(b, (nn.Linear, BayesianLinear)):
#             wandb.log(
#                 {"layer_weights": wandb.Histogram(to_np(b.weight.data.flatten()))},
#                 commit=False,
#             )
#             break
