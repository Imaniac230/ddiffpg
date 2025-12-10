import numpy as np


class LinearSchedule:
    def __init__(self, start_val, end_val, total_iters=5):
        self.start_val = start_val
        self.end_val = end_val
        self.total_iters = total_iters
        self.count = 0
        self.last_val = self.start_val

    def step(self):
        if self.count > self.total_iters:
            return self.last_val
        ratio = self.count / self.total_iters
        val = ratio * (self.end_val - self.start_val) + self.start_val
        self.last_val = val
        self.count += 1
        return val

    def val(self):
        return self.last_val


class ExponentialSchedule:
    def __init__(self, start_val, gamma, end_val=None):
        self.start_val = start_val
        self.end_val = end_val
        self.gamma = gamma
        if end_val is not None:
            self.total_iters = int((np.log(end_val) - np.log(start_val)) / np.log(gamma))
        else:
            self.total_iters = None
        self.count = 0
        self.last_val = self.start_val

    def step(self):
        if self.total_iters is not None and self.count > self.total_iters:
            return self.last_val
        val = self.last_val * self.gamma
        self.last_val = val
        self.count += 1
        return val

    def val(self):
        return self.last_val


class TanhSchedule:
    def __init__(self, start_val, end_val, start_step, end_step, gamma=10e-6):
        self.start_val = start_val
        self.end_val = end_val
        self.start_step = start_step
        self.end_step = end_step
        self.gamma = gamma
        self.center_step = (self.end_step - self.start_step) / 2

    def val(self, step):
        val = np.tanh(self.gamma * (step - self.center_step))
        # map to proper range
        val = (val + 1) / 2
        return val

# NOTE: diffusion_policy uses a cosine scheduler for the transformer lr directly from diffusers, but that doesn't allow setting things like min/max or max step saturation.
# Specifying a manual cosine scheduler, which allows us to set min/max values, clamps values beyond max steps, and calculates a value for the given step
# instead of stepping internally.
# This behaves exactly the same as diffusers for min_val: 0 and max_val: 1e-3 for all steps until max_steps.
class CosineWarmupSchedule:
    def __init__(self, warmup_steps, max_steps, min_val, max_val) -> None:
        self.min_val = min_val
        self.max_val = max_val
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def val(self, step):
        # linear warmup
        if step < self.warmup_steps:
            return self.max_val * (step + 1) / self.warmup_steps
        # saturation
        if step > self.max_steps:
            return self.min_val
        # cosine decay down to min learning rate
        decay_ratio = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        assert 0 <= decay_ratio <= 1
        # coeff starts at 1 and goes to 0
        coeff = 0.5 * (1.0 + np.cos(np.pi * decay_ratio))
        return self.min_val + coeff * (self.max_val - self.min_val)
