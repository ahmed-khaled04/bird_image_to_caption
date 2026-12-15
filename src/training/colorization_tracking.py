"""Colorization TensorBoard events with one curve per continued run."""

from contextlib import contextmanager
import json
import math
from pathlib import Path

from src.training.tracking import _summary_writer


class ColorizationTracking:
    def __init__(self, writer):
        self.writer = writer
        self.best_val_loss = math.inf
        self.best_epoch = None

    def log_epoch(self, row):
        epoch = row["epoch"]
        if row["val_loss"] < self.best_val_loss:
            self.best_val_loss = row["val_loss"]
            self.best_epoch = epoch
        for tag, value in (
            ("loss/train", row["train_loss"]),
            ("loss/validation", row["val_loss"]),
            ("summary/best_val_loss", self.best_val_loss),
            ("summary/best_epoch", self.best_epoch),
            ("time/epoch_seconds", row["seconds"]),
        ):
            self.writer.add_scalar(tag, value, epoch)
        for series, key in (("used", "learning_rates_used"), ("next", "learning_rates")):
            for group, rate in enumerate(row[key]):
                self.writer.add_scalar(f"learning_rate/{series}/group_{group}", rate, epoch)

    def log_checkpoints(self, checkpoints, epoch):
        self.writer.add_text("run/best_checkpoint", str(checkpoints.best), epoch)
        self.writer.add_text("run/latest_checkpoint", str(checkpoints.latest), epoch)


@contextmanager
def colorization_tracking(log_dir, config, epochs, history, resume_from):
    """Replay persisted epochs in a new directory before appending fresh ones."""
    log_dir.mkdir(parents=True, exist_ok=False)
    with _summary_writer()(log_dir=str(log_dir), flush_secs=10) as writer:
        writer.add_text("run/config", json.dumps({**config, "target_epochs": epochs}, indent=2))
        if resume_from is not None:
            writer.add_text("run/resumed_from", str(Path(resume_from).expanduser().resolve()))
        tracking = ColorizationTracking(writer)
        for row in history:
            tracking.log_epoch(row)
        writer.flush()
        try:
            yield tracking
        finally:
            writer.flush()
