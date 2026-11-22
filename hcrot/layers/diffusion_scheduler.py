import math
from typing import Optional, Tuple, Union
from typing_extensions import *
from collections import OrderedDict
from dataclasses import dataclass

# The scheduler is host-side code (it runs in the user's sampling/training
# loop), so it is plain NumPy.  Model outputs are converted with ``np.asarray``,
# which also accepts MLX arrays.
import numpy as np
from numpy.typing import *

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))

def betas_for_alpha_bar(
        num_diffusion_timesteps: int,
        max_beta: float = 0.999,
        alpha_transform_type: str = "cosine",
    ) -> NDArray:
    if alpha_transform_type == "cosine":
        alpha_bar_fn = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    elif alpha_transform_type == "exp":
        alpha_bar_fn = lambda t: np.exp(t * -12.0)
    else:
        raise ValueError(f"Unsupported alpha_transform_type: {alpha_transform_type}")
    
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta))
    
    return np.array(betas, dtype=np.float32)

@dataclass
class DDPMSchedulerOutput(OrderedDict):
    def __init__(self, prev_sample: NDArray, pred_original_sample: Optional[NDArray] = None):
        self.prev_sample = prev_sample
        self.pred_original_sample = pred_original_sample

class DDPMScheduler:
    def __init__(
            self,
            num_train_timesteps: int = 1000,
            beta_start: float = 0.0001,
            beta_end: float = 0.02,
            beta_schedule: str = "linear",
            clip_sample_range: float = 1.0
        ):
        if beta_schedule == "linear":
            self.betas = np.linspace(beta_start, beta_end, num_train_timesteps, dtype=np.float32)
        elif beta_schedule == "scaled_linear":
            self.betas = np.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=np.float32)
        elif beta_schedule == "squaredcos_cap_v2":
            self.betas = betas_for_alpha_bar(num_train_timesteps)
        elif beta_schedule == "sigmoid":
            betas = np.linspace(-6, 6, num_train_timesteps)
            self.betas = (_sigmoid(betas) * (beta_end - beta_start) + beta_start).astype(np.float32)
        else:
            raise NotImplementedError(f"{beta_schedule} is not implemented for {self.__class__}")
        
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = None

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)
        self.one = np.array(1.0)

        self.init_noise_sigma = 1.0
        self.clip_sample_range = clip_sample_range

        self.custom_timesteps = False
        self.timesteps = np.arange(0, num_train_timesteps)[::-1]

    def scale_model_input(self, sample: NDArray, timestep: Optional[NDArray] = None) -> NDArray:
        return sample
    
    def set_timesteps(
            self,
            num_inference_steps: Optional[int] = None,
        ) -> None:
        timesteps = np.linspace(0, self.num_train_timesteps - 1, num_inference_steps).round()[::-1].astype(np.int64)
        self.timesteps = timesteps

    def step(
            self,
            model_output: NDArray,
            timestep: NDArray,
            sample: NDArray
        ) -> DDPMSchedulerOutput:
        model_output = np.asarray(model_output)
        sample = np.asarray(sample)
        t = int(timestep)
        prev_t = int(self.previous_timestep(t))

        # 1. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # 2. compute predicted original sample from predicted noise also called
        # prediction_type = epsilon
        pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)

        # 3. Clip prediction x_0
        pred_original_sample = np.clip(pred_original_sample, -self.clip_sample_range, self.clip_sample_range)

        # 4. Compute coefficients for pred_original_sample and current sample x_t
        pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5) * current_beta_t) / beta_prod_t
        current_sample_coeff = current_alpha_t ** (0.5) * beta_prod_t_prev / beta_prod_t

        # 5. Compute predicted previous sample u_t
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample
        
        # 6. Add noise
        # variance_type: fixed_small
        variance = 0
        if t > 0:
            variance_noise = np.random.randn(*model_output.shape).astype(model_output.dtype)
            variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * current_beta_t
            variance = (np.clip(variance, a_min=1e-20, a_max=None) ** 0.5) * variance_noise
        
        pred_prev_sample = pred_prev_sample + variance

        return DDPMSchedulerOutput(prev_sample=pred_prev_sample, pred_original_sample=pred_original_sample)

    def add_noise(
            self,
            original_samples: NDArray,
            noise: NDArray,
            timesteps: NDArray,
        ) -> NDArray:
        original_samples = np.asarray(original_samples)
        noise = np.asarray(noise)
        timesteps = np.asarray(timesteps)

        sqrt_alpha_prod = self.alphas_cumprod[timesteps] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod[..., np.newaxis]
        
        sqrt_one_minus_alpha_prod = (1 - self.alphas_cumprod[timesteps]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod[..., np.newaxis]

        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples

    def previous_timestep(self, timestep: int) -> NDArray:
        timestep = int(timestep)
        if self.custom_timesteps or self.num_inference_steps:
            index = np.nonzero((self.timesteps == timestep))[0][0]
            if index == self.timesteps.shape[0] - 1:
                prev_t = np.array(-1)
            else:
                prev_t = self.timesteps[index + 1]
        else:
            prev_t = timestep - 1
        return prev_t


@dataclass
class FlowMatchEulerDiscreteSchedulerOutput(OrderedDict):
    def __init__(self, prev_sample: NDArray):
        self.prev_sample = prev_sample

class FlowMatchEulerDiscreteScheduler:
    """Euler scheduler for flow-matching models (host-side, plain NumPy).

    Like ``DDPMScheduler`` it accepts NumPy or MLX arrays and returns NumPy.
    ``set_timesteps`` must be called before sampling: it builds the sigma
    schedule *including the terminal sigma* that ``step`` needs.
    """
    def __init__(
            self,
            num_train_timesteps: int = 1000,
            shift: float = 1.0,
            use_dynamic_shifting: bool = False,
            base_shift: Optional[float] = 0.5,
            max_shift: Optional[float] = 1.15,
            base_image_seq_len: int = 256,
            max_image_seq_len: int = 4096,
            invert_sigmas: bool = False,
            shift_terminal: Optional[float] = None,
            use_karras_sigmas: bool = False,
            use_exponential_sigmas: bool = False,
            use_beta_sigmas: bool = False,
            time_shift_type: Literal["exponential", "linear"] = "exponential"
        ):
        if sum([use_beta_sigmas, use_exponential_sigmas, use_karras_sigmas]) > 1:
            raise ValueError("Only one of `use_beta_sigmas`, `use_exponential_sigmas`, `use_karras_sigmas` can be used.")
        if time_shift_type not in {"exponential", "linear"}:
            raise ValueError(f"Unsupported time_shift_type: {time_shift_type}")

        self.num_train_timesteps = num_train_timesteps
        self.use_dynamic_shifting = use_dynamic_shifting
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len
        self.invert_sigmas = invert_sigmas
        self.shift_terminal = shift_terminal
        self.use_karras_sigmas = use_karras_sigmas
        self.use_exponential_sigmas = use_exponential_sigmas
        self.use_beta_sigmas = use_beta_sigmas
        self.time_shift_type = time_shift_type

        timesteps = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()

        sigmas = timesteps / num_train_timesteps
        if not use_dynamic_shifting:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.timesteps = sigmas * num_train_timesteps

        self._step_index = None
        self._begin_index = None
        self.num_inference_steps = None
        self._custom_timesteps = False  # True when set_timesteps(timesteps=...) decoupled timesteps from sigmas

        self._shift = shift

        self.sigmas = sigmas
        self.sigmas_min = float(self.sigmas[-1])
        self.sigmas_max = float(self.sigmas[0])

    def __len__(self) -> int:
        return self.num_train_timesteps

    @property
    def shift(self):
        return self._shift

    @property
    def step_index(self):
        return self._step_index

    @property
    def begin_index(self):
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def set_shift(self, shift: float):
        self._shift = shift

    def set_timesteps(
            self,
            num_inference_steps: Optional[int] = None,
            sigmas: Optional[NDArray] = None,
            mu: Optional[float] = None,
            timesteps: Optional[NDArray] = None,
        ) -> None:
        if self.use_dynamic_shifting and mu is None:
            raise ValueError("`mu` must be passed when `use_dynamic_shifting` is set to be `True`")
        if sigmas is not None and timesteps is not None and len(sigmas) != len(timesteps):
            raise ValueError("`sigmas` and `timesteps` should have the same length")
        if num_inference_steps is not None:
            if (sigmas is not None and len(sigmas) != num_inference_steps) or (
                timesteps is not None and len(timesteps) != num_inference_steps
            ):
                raise ValueError(
                    "`sigmas` and `timesteps` should have the same length as num_inference_steps, if `num_inference_steps` is provided"
                )
        elif sigmas is not None:
            num_inference_steps = len(sigmas)
        elif timesteps is not None:
            num_inference_steps = len(timesteps)
        else:
            raise ValueError("One of `num_inference_steps`, `sigmas` or `timesteps` must be provided")

        self.num_inference_steps = num_inference_steps

        is_timesteps_provided = timesteps is not None
        if is_timesteps_provided:
            timesteps = np.asarray(timesteps).astype(np.float32)

        if sigmas is None:
            if timesteps is None:
                timesteps = np.linspace(
                    self._sigma_to_t(self.sigmas_max), self._sigma_to_t(self.sigmas_min), num_inference_steps
                )
            sigmas = timesteps / self.num_train_timesteps
        else:
            sigmas = np.asarray(sigmas).astype(np.float32)
            num_inference_steps = len(sigmas)

        if self.use_dynamic_shifting:
            sigmas = self.time_shift(mu, 1.0, sigmas)
        else:
            sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

        if self.shift_terminal:
            sigmas = self.stretch_shift_to_terminal(sigmas)

        if self.use_karras_sigmas:
            sigmas = self._convert_to_karras(sigmas, num_inference_steps)
        elif self.use_exponential_sigmas:
            sigmas = self._convert_to_exponential(sigmas, num_inference_steps)
        elif self.use_beta_sigmas:
            sigmas = self._convert_to_beta(sigmas, num_inference_steps)

        sigmas = np.asarray(sigmas, dtype=np.float32)
        if not is_timesteps_provided:
            timesteps = sigmas * self.num_train_timesteps
        else:
            timesteps = np.asarray(timesteps, dtype=np.float32)

        if self.invert_sigmas:
            sigmas = 1.0 - sigmas
            timesteps = sigmas * self.num_train_timesteps
            sigmas = np.concatenate([sigmas, np.ones(1, dtype=np.float32)])
        else:
            sigmas = np.concatenate([sigmas, np.zeros(1, dtype=np.float32)])

        self.timesteps = timesteps
        self.sigmas = sigmas
        self._custom_timesteps = is_timesteps_provided
        self._step_index = None
        self._begin_index = None

    def _sigma_to_t(self, sigma: float) -> float:
        return sigma * self.num_train_timesteps

    def time_shift(self, mu: float, sigma: float, t: NDArray) -> NDArray:
        if self.time_shift_type == "exponential":
            return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)
        return mu / (mu + (1 / t - 1) ** sigma)

    def stretch_shift_to_terminal(self, t: NDArray) -> NDArray:
        """Stretch the shifted schedule so that its last sigma equals ``shift_terminal``."""
        one_minus_z = 1 - t
        scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
        return 1 - (one_minus_z / scale_factor)

    def _convert_to_karras(self, in_sigmas: NDArray, num_inference_steps: int) -> NDArray:
        sigma_min, sigma_max = float(in_sigmas[-1]), float(in_sigmas[0])
        rho = 7.0
        ramp = np.linspace(0, 1, num_inference_steps)
        min_inv_rho = sigma_min ** (1 / rho)
        max_inv_rho = sigma_max ** (1 / rho)
        return (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho

    def _convert_to_exponential(self, in_sigmas: NDArray, num_inference_steps: int) -> NDArray:
        sigma_min, sigma_max = float(in_sigmas[-1]), float(in_sigmas[0])
        return np.exp(np.linspace(math.log(sigma_max), math.log(sigma_min), num_inference_steps))

    def _convert_to_beta(self, in_sigmas: NDArray, num_inference_steps: int, alpha: float = 0.6, beta: float = 0.6) -> NDArray:
        try:
            import scipy.stats
        except ImportError as exc:
            raise ImportError("`use_beta_sigmas=True` requires scipy (`pip install scipy`).") from exc
        sigma_min, sigma_max = float(in_sigmas[-1]), float(in_sigmas[0])
        ppf = scipy.stats.beta.ppf(1 - np.linspace(0, 1, num_inference_steps), alpha, beta)
        return sigma_min + ppf * (sigma_max - sigma_min)

    def index_for_timestep(self, timestep: float, schedule_timesteps: Optional[NDArray] = None) -> int:
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        indices = np.flatnonzero(np.asarray(schedule_timesteps) == float(timestep))
        if len(indices) == 0:
            raise ValueError(f"timestep {float(timestep)} is not in the schedule; pass a value from `scheduler.timesteps`")

        # The very first step of an image-to-image schedule can be skipped, so
        # a repeated timestep resolves to its second occurrence (as in diffusers).
        pos = 1 if len(indices) > 1 else 0
        return int(indices[pos])

    def sigma_for_timestep(self, timestep: float) -> float:
        """Noise level ``sigma`` for ``timestep``.

        A value that is in ``self.timesteps`` returns the schedule's own sigma
        (same as diffusers).  Any other value in ``[0, num_train_timesteps]`` is
        fine for noising (e.g. integer training timesteps after ``set_timesteps``
        or with ``shift != 1``): schedules are built as
        ``timesteps = sigmas * num_train_timesteps``, so ``sigma = t / T``.
        """
        t = float(timestep)
        hits = np.flatnonzero(np.asarray(self.timesteps) == t)
        if len(hits) > 0:
            return float(self.sigmas[int(hits[1] if len(hits) > 1 else hits[0])])

        if not self._custom_timesteps:
            if not 0.0 <= t <= self.num_train_timesteps:
                raise ValueError(f"timestep {t} is outside [0, {self.num_train_timesteps}]")
            return t / self.num_train_timesteps

        # user supplied `timesteps` are independent of the sigmas: interpolate.
        xs = np.asarray(self.timesteps, dtype=np.float64)
        ys = np.asarray(self.sigmas[: len(xs)], dtype=np.float64)
        if not xs.min() <= t <= xs.max():
            raise ValueError(f"timestep {t} is outside the schedule range [{xs.min()}, {xs.max()}]")
        order = np.argsort(xs)
        return float(np.interp(t, xs[order], ys[order]))

    def _init_step_index(self, timestep: float):
        if self.begin_index is None:
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def scale_noise(
            self,
            sample: NDArray,
            timestep: Union[float, NDArray],
            noise: Optional[NDArray] = None,
        ) -> NDArray:
        """Forward process: ``sigma * noise + (1 - sigma) * sample``."""
        if noise is None:
            raise ValueError("`noise` must be provided")
        sample = np.asarray(sample)
        noise = np.asarray(noise)
        timestep = np.atleast_1d(np.asarray(timestep))

        if self.begin_index is None:
            sigma = np.array([self.sigma_for_timestep(t) for t in timestep])
        elif self.step_index is not None:
            sigma = self.sigmas[[self.step_index] * timestep.shape[0]]
        else:
            sigma = self.sigmas[[self.begin_index] * timestep.shape[0]]

        sigma = sigma.astype(sample.dtype).flatten()
        while len(sigma.shape) < len(sample.shape):
            sigma = sigma[..., None]

        return sigma * noise + (1.0 - sigma) * sample

    def add_noise(self, original_samples: NDArray, noise: NDArray, timesteps: NDArray) -> NDArray:
        """Same call order as ``DDPMScheduler.add_noise``."""
        return self.scale_noise(original_samples, timesteps, noise)
    
    def step(
            self,
            model_output: NDArray,
            timestep: float,
            sample: NDArray,
            per_token_timesteps: Optional[NDArray] = None,
            return_dict: bool = True,
        ) -> Union[FlowMatchEulerDiscreteSchedulerOutput, tuple]:
        if isinstance(timestep, (int, np.integer)):
            raise ValueError(
                "Passing integer indices as timesteps is not supported. Pass one of "
                "`scheduler.timesteps` (float) instead."
            )

        model_output = np.asarray(model_output)
        sample = np.asarray(sample)

        if self.step_index is None:
            self._init_step_index(timestep)

        if per_token_timesteps is not None:
            per_token_sigmas = np.asarray(per_token_timesteps) / self.num_train_timesteps

            sigmas = self.sigmas[:, None, None]
            lower_mask = sigmas < per_token_sigmas[None] - 1e-6
            lower_sigmas = (lower_mask * sigmas).max(axis=0)

            current_sigma = per_token_sigmas[..., None]
            next_sigma = lower_sigmas[..., None]
            dt = current_sigma - next_sigma
        else:
            sigma = self.sigmas[self.step_index]
            sigma_next = self.sigmas[self.step_index + 1]
            dt = sigma_next - sigma

        prev_sample = (sample + dt * model_output).astype(model_output.dtype)

        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)