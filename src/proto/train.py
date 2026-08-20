from pathlib import Path

import pyrootutils
import torch

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

# ------------------------------------------------------------------------------------ #
# `pyrootutils.setup_root(...)` is recommended at the top of each start file
# to make the environment more robust and consistent
#
# the line above searches for ".git" or "pyproject.toml" in present and parent dirs
# to determine the project root dir
#
# adds root dir to the PYTHONPATH (if `pythonpath=True`)
# so this file can be run from any place without installing project as a package
#
# sets PROJECT_ROOT environment variable which is used in "configs/paths/default.yaml"
# this makes all paths relative to the project root
#
# additionally loads environment variables from ".env" file (if `dotenv=True`)
#
# you can get away without using `pyrootutils.setup_root(...)` if you:
# 1. move this file to the project root dir or install project as a package
# 2. modify paths in "configs/paths/default.yaml" to not use PROJECT_ROOT
# 3. always run this file from the project root dir
#
# https://github.com/ashleve/pyrootutils
# ------------------------------------------------------------------------------------ #

from typing import List, Optional, Tuple

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig
from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
from pytorch_lightning.loggers.logger import Logger
import torch.nn as nn

import utils

from src.proto.push import push_prototypes

log = utils.get_pylogger(__name__)


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[dict, dict]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator which applies extra utilities
    before and after the call.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.

    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating Backbone <{cfg.model.proto.features._target_}>")
    net: nn.Module = hydra.utils.instantiate(cfg.model.proto.features)

    if cfg.get("ckpt_path"):
        log.info(f"Loading Backbone weights from <{cfg.ckpt_path}>")
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        state_dict = {k.replace("net.", "", 1): v for k, v in ckpt["state_dict"].items() if k.startswith("net.")}
        error = net.load_state_dict(state_dict, strict=False)
        log.info(f"Backbone weights loaded with error: {error}")

    log.info(f"Instantiating Backbone <{cfg.model.proto._target_}>")
    proto: nn.Module = hydra.utils.instantiate(cfg.model.proto, features=net)

    log.info(f"Loading Trained Model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model, proto=proto)
    if cfg.get("ckpt_path_proto"):
        log.info(f"Loading proto weights from <{cfg.ckpt_path_proto}>")
        ckpt = torch.load(cfg.ckpt_path_proto, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        # No optimizer/scheduler/epoch state restored — fresh start for new phase
    model.set_target_shift(cfg.target_shift)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("push_prototypes"):
        log.info("Pushing Prototypes to real samples in the training set...")
        datamodule.setup()
        push_prototypes(
            prototype_network_parallel=model,
            dataset=datamodule.data_train,
            device="cpu",
        )
        Path(cfg.paths.output_dir + "/checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), cfg.paths.output_dir + "/checkpoints/push-model.pth")

    if cfg.trainer.get("auto_lr_find"):
        lr_finder = trainer.tuner.lr_find(model=model, datamodule=datamodule)
        # Plot with
        fig = lr_finder.plot(suggest=True)
        fig.show()
        # Pick point based on plot, or get suggestion
        new_lr = lr_finder.suggestion()
        print(f"New LR: {new_lr}")
        # update hparams of the model
        model.hparams.lr = new_lr

    if cfg.get("train"):
        for name, p in model.named_parameters():
            if p.requires_grad:
                print("TRAIN:", name)
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule)

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="train_model_proto.yaml")
def main(cfg: DictConfig) -> Optional[float]:

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = utils.get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
