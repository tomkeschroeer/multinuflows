import torch as T

import pytorch_lightning as pl
from nflows import flows, distributions

from mattstools.bayesian import contains_bayesian_layers, prior_loss
from mattstools.modules import DeepSet, DenseNetwork
from mattstools.flows.transforms import stacked_norm_flow
from mattstools.gnets.modules import GraphNeuralNetwork

from src.utils import define_wandb_metrics


class NeutrinoFlow(pl.LightningModule):
    """A conditional flow for neutrino momentum estimation"""

    def __init__(
        self,
        *,
        xz_dim: int,
        ctxt_dim: list,
        embed_kwargs: dict,
        deepset_kwargs: dict,
        flow_kwargs: dict,
        prior_weight: float = 0.0,
    ) -> None:
        """
        Args:
            xz_dim: Dimension of the data and latent space for the flow
            ctxt_dim: List containins the shapes for the context information
                [misc, met, leptons, jets]
            gnn_kwargs: Kwargs for setting up the gnn
            embd_kwargs: Kwargs for the context embedding network
            flow_kwargs: Kwargs for setting up the flow
            prior_weight: The weight to apply to the bayesian prior (usually 1/n_train)
        """
        super().__init__()
        self.save_hyperparameters()

        # Split the input dimension into its component parts
        self.misc_dim = ctxt_dim[0]
        self.met_dim = ctxt_dim[1]
        self.lep_dim = ctxt_dim[2]
        self.jet_dim = ctxt_dim[3]

        # Declare the upcoming metrics for wandb
        define_wandb_metrics(
            "train/loss",
            "train/neg_log_liklihood",
            "train/prior",
            "val/loss",
            "val/neg_log_liklihood",
            "val/prior",
        )

        # Initialise the deep set
        self.jet_deepset = DeepSet(
            inpt_dim=self.jet_dim,
            ctxt_dim=self.misc_dim + self.met_dim + self.lep_dim,
            **deepset_kwargs,
        )

        # Initialise the context embedding network
        self.embed_net = DenseNetwork(
            inpt_dim=self.misc_dim
            + self.met_dim
            + self.lep_dim
            + self.jet_deepset.outp_dim,
            **embed_kwargs,
        )

        # Save the flow: a combination of the inn and a gaussian
        self.flow = flows.Flow(
            stacked_norm_flow(
                xz_dim=xz_dim, ctxt_dim=self.embed_net.outp_dim, **flow_kwargs
            ),
            distributions.StandardNormal([xz_dim]),
        )

        # Check to see if the network has any bayesian layers
        self.do_bayesian = contains_bayesian_layers(self)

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

        # Pass the jet tensor through the deep set
        jet = self.jet_deepset(
            inpt=jet,
            mask=T.all(jet == 0, dim=-1),  # Expecting the jets to be 0 padded
            ctxt=T.cat([misc, met, lep], dim=-1),
        )

        # Combine all inputs and pass through the embedding network
        ctxt = self.embed_net(T.cat([misc, met, lep, jet], dim=-1))

        ## Return the context and the neutrino target
        return ctxt, nu

    def forward(self, sample: tuple) -> T.Tensor:
        """Combination of the get_flow_tensors and log_prob methods to allow the
        forward hooks used by other packages to be activated during training
        """
        ctxt, neut = self._get_flow_tensors(sample)
        log_lik = -self.flow.log_prob(neut, context=ctxt)
        return log_lik

    def training_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik = self(batch).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        loss = log_lik + self.hparams.prior_weight * prior  # type: ignore
        self.log("train/neg_log_liklihood", log_lik)
        self.log("train/prior", prior)
        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch: tuple, _batch_idx: int) -> T.Tensor:
        log_lik = self(batch).mean()
        prior = prior_loss(self) if self.do_bayesian else T.zeros_like(log_lik)
        loss = log_lik + self.hparams.prior_weight * prior  # type: ignore
        self.log("train/neg_log_liklihood", log_lik)
        self.log("train/prior", prior)
        self.log("train/loss", loss)
        return loss

    def generate(self, batch: tuple, n_points: int = 1) -> T.Tensor:
        """Generate points in the X space by sampling from the latent"""
        ctxt, _ = self._get_flow_tensors(batch)
        generated = self.flow.sample(n_points, context=ctxt).squeeze()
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
