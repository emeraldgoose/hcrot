from typing_extensions import *
from dataclasses import dataclass

from hcrot._backend import np  # GPU(CuPy) 학습을 위해 호스트 numpy 대신 백엔드 사용
from numpy.typing import *
from typing_extensions import *

import hcrot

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
        elif beta_schedule == "sigmiod":
            betas = np.linspace(-6, 6, num_train_timesteps)
            self.betas = hcrot.utils.sigmoid(betas) * (beta_end - beta_start) + beta_start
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
        t = timestep
        prev_t = self.previous_timestep(t)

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
        pred_original_sample = pred_original_sample.clip(-self.clip_sample_range, self.clip_sample_range)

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
    """Flow Matching 오일러 스케줄러 — diffusers FlowMatchEulerDiscreteScheduler의 numpy 포팅.

    학습: t를 이산화해 timesteps[i] (== sigmas[i] * num_train_timesteps)를 모델에 넘기고
        x_t = (1 - sigma) * x0 + sigma * noise, 목표(속도) v = noise - x0 — velocity 예측.
    샘플링: 오일러 적분 x_{t+dt} = x_t + dt * v_hat, dt = sigma_next - sigma (< 0, 노이즈→데이터).
    sigma = timestep / num_train_timesteps (timesteps = sigmas * N이므로 정확한 역변환).
    """

    def __init__(
            self,
            num_train_timesteps: int = 1000,
            shift: float = 1.0,
        ):
        timesteps = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        sigmas = timesteps / num_train_timesteps
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)  # timestep shifting (SD3 방식)
        self.timesteps = (sigmas * num_train_timesteps).astype(np.float32)

        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = None
        self.shift = shift
        self.sigmas = sigmas.astype(np.float32)
        self.sigma_min = float(self.sigmas[-1])
        self.sigma_max = float(self.sigmas[0])
        self.init_noise_sigma = 1.0  # flow matching은 모델 입력/초기 노이즈 스케일링이 불필요

    def scale_model_input(self, sample: NDArray, timestep: Optional[NDArray] = None) -> NDArray:
        return sample

    def set_timesteps(self, num_inference_steps: Optional[int] = None) -> None:
        if num_inference_steps is None:
            raise ValueError('num_inference_steps must be provided')

        t = np.linspace(
            self.sigma_max * self.num_train_timesteps,
            self.sigma_min * self.num_train_timesteps,
            num_inference_steps,
            dtype=np.float32,
        )
        sigmas = t / self.num_train_timesteps
        sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

        self.num_inference_steps = num_inference_steps
        self.timesteps = (sigmas * self.num_train_timesteps).astype(np.float32)
        self.sigmas = np.append(sigmas, np.float32(0.0)).astype(np.float32)  # 종단 sigma 0

    def scale_noise(self, sample: NDArray, timestep: NDArray, noise: NDArray) -> NDArray:
        """학습용 forward process — x_t = (1 - sigma) * x0 + sigma * noise.

        timestep은 sample과 같은 백엔드의 배열(호스트 numpy / cupy)로 넘긴다.
        numpy 모듈 함수를 쓰지 않아 어느 백엔드에서든 동작한다.
        """
        sigma = timestep / self.num_train_timesteps
        sigma = sigma.reshape((-1,) + (1,) * (sample.ndim - sigma.ndim))
        return sigma * noise + (1.0 - sigma) * sample

    def step(
        self,
        model_output: NDArray,
        timestep: NDArray,
        sample: NDArray,
    ) -> FlowMatchEulerDiscreteSchedulerOutput:
        index = self._index_for_timestep(timestep)
        sigma = self.sigmas[index]
        sigma_next = self.sigmas[index + 1]
        dt = sigma_next - sigma
        prev_sample = sample + dt * model_output
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)

    def _index_for_timestep(self, timestep) -> int:
        indices = np.nonzero(self.timesteps == timestep)[0]
        if len(indices) == 0:
            raise ValueError(f'timestep {timestep} is not in the schedule')
        return int(indices[0])