import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

class EarlyStoppingFlow(EarlyStopping):
    def _run_early_stopping_check(self, trainer: "pl.Trainer") -> None:
        """Checks whether the early stopping condition is met and if so tells the trainer to stop the training."""
        logs = trainer.callback_metrics

        if trainer.fast_dev_run or not self._validate_condition_metric(  # disable early_stopping with fast_dev_run
            logs
        ):  # short circuit if metric not present
            return

        current = logs[self.monitor].squeeze()
        should_stop, reason = self._evaluate_stopping_criteria(current)
        # stop every ddp process if any world process decides to stop
        should_stop = trainer.strategy.reduce_boolean_decision(should_stop, all=False)
        flow_num = int(self.monitor.split("/")[1].split("_")[1])
        # trainer.should_stop = trainer.should_stop or should_stop
        if should_stop and trainer.model.flows[flow_num].parameters().__next__().requires_grad == True:
            print(f"STOPPING FLOW {flow_num}")
            for par in trainer.model.flows[flow_num].parameters():
                par.requires_grad = False
            for par in trainer.model.target_norms.parameters():
                par.requires_grad = False
            for par in trainer.model.transformer.parameters():
                par.requires_grad = False
            for key in trainer.model.input_dimensions.keys():
                for par in getattr(trainer.model, key + "_mlp").parameters():
                    par.requires_grad = False
            self.stopped_epoch = trainer.current_epoch
            trainer_should_stop = True
            for m in trainer.model.flows:
                trainer_should_stop = trainer_should_stop and not m.parameters().__next__().requires_grad
            trainer.should_stop = trainer.should_stop or trainer_should_stop
        if reason and self.verbose:
            self._log_info(trainer, reason, self.log_rank_zero_only)