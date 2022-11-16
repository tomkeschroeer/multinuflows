import pytorch_lightning as pl


class NuRegDatamodule(pl.LightningDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.save_hyperparameters()
