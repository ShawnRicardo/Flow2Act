"""The original GR00T Trainer plus rank-local teacher and scalar auxiliary logs."""

from gr00t.experiment.trainer import Gr00tTrainer
import torch.distributed as dist

from .teacher import FrozenDA3Teacher


class Flow2ActTrainer(Gr00tTrainer):
    def __init__(self, *args, teacher_weights_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_weights_dir = teacher_weights_dir
        self.teacher = None
        self._auxiliary_totals = {}
        self._auxiliary_count = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        batch = dict(inputs["inputs"])
        if "teacher_images" in batch:
            if self.teacher is None:
                if self.teacher_weights_dir is None:
                    raise ValueError("Static/motion training requires --teacher-weights-dir")
                self.teacher = FrozenDA3Teacher(self.teacher_weights_dir, self.args.device)
            batch["teacher_features"] = self.teacher(batch.pop("teacher_images"))
        loss, output = super().compute_loss(
            model, {"inputs": batch}, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        for key, value in output.items():
            if key.startswith(("loss_", "metric_")):
                value = value.detach().float()
                self._auxiliary_totals[key] = self._auxiliary_totals.get(key, 0) + value
        self._auxiliary_count += 1
        return (loss, output) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs and self._auxiliary_count:
            for key, value in self._auxiliary_totals.items():
                average = value / self._auxiliary_count
                if dist.is_initialized():
                    dist.all_reduce(average)
                    average /= dist.get_world_size()
                logs[key] = average.item()
            self._auxiliary_totals.clear()
            self._auxiliary_count = 0
        super().log(logs, start_time)
