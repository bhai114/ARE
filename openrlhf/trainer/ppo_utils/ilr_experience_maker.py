import time
from abc import ABC
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import List, Optional, Tuple, Union

import ray
import torch

from openrlhf.datasets.utils import zero_pad_sequences
from openrlhf.models.utils import compute_approx_kl, compute_reward, masked_mean, process_sequences
from openrlhf.trainer.ray.ilr_launcher import ILRRayActorGroup
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.remote_rm_utils import remote_rm_fn_ray
import math
from openrlhf.trainer.ray.vllm_engine import batch_vllm_engine_call
logger = init_logger(__name__)


def to(tensor: Union[torch.Tensor, list[torch.Tensor]], device):
    if isinstance(tensor, list):
        return [to(t, device) for t in tensor]
    return tensor.to(device) if isinstance(tensor, torch.Tensor) else tensor


def pin_memory(tensor: Union[torch.Tensor, list[torch.Tensor]]):
    if isinstance(tensor, list):
        return [pin_memory(t) for t in tensor]
    return tensor.pin_memory() if isinstance(tensor, torch.Tensor) else tensor


import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import numpy as np
from scipy.integrate import quad
import warnings

# Add Algorithms directory to path
# Handle both script execution and IPython/Jupyter
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Running in IPython/Jupyter
    script_dir = os.getcwd()
    
algorithms_path = os.path.join(script_dir, 'Algorithms')
if os.path.exists(algorithms_path):
    sys.path.insert(0, algorithms_path)
else:
    # Try current directory if Algorithms folder not found
    sys.path.insert(0, os.path.join(script_dir, 'Algorithms'))




def newtonsMethodBounded(objfunc, x_0, x_min, x_max, options):
    """
    Bounded Newton's method with backtracking line search.
    """
    x_i = x_0
    lv_newton = 1
    
    # Options extraction
    max_iter = options.get('max_iter', 15)
    max_ls_iter = options.get('max_ls_iter', 15)
    tau_0 = options.get('tau_0', 0.1)
    tau_shrink = options.get('tau', 0.5)
    min_delta = options.get('min_delta', 1e-3)

    # Evaluate objective function value and derivative
    f_x, df_dx = objfunc(x_i)

    while lv_newton <= max_iter:
        # Newton's method with backtracking line search
        lv_ls = 1
        ls_tau = tau_0
        
        x_test = x_i  # Initialize
        f_x_test = f_x
        df_dx_test = df_dx
        
        line_search_converged = False
        
        while lv_ls <= max_ls_iter:
            # Avoid division by zero
            if abs(df_dx) < 1e-10:
                step = 0
            else:
                step = f_x / df_dx
                
            x_test = x_i - ls_tau * step
            
            # Evaluate at new point
            f_x_test, df_dx_test = objfunc(x_test)
            
            # Check decreased cost and bounds
            if f_x_test < f_x and x_min <= x_test <= x_max:
                x_i = x_test
                line_search_converged = True
                break
            else:
                ls_tau = tau_shrink * ls_tau
                lv_ls += 1
                
        if not line_search_converged:
            warnings.warn('Line search failed to converge.')
        
        # Check convergence criteria
        # Handle cases where f_x is 0 to avoid division by zero
        if abs(f_x) < 1e-10:
             rel_change = 0
        else:
             rel_change = (f_x - f_x_test) / f_x

        if rel_change <= min_delta:
            break
        else:
            f_x = f_x_test
            df_dx = df_dx_test
            lv_newton += 1
            
    if lv_newton > max_iter:
        warnings.warn("Newton's method failed to converge.")
        
    return x_i

def getAlphaStar(epsilon, lower_bound, upper_bound):
    # Setup options
    options = {
        'max_iter': 15,
        'min_delta': 1e-3,
        'tau_0': 0.1,
        'tau': 0.5,
        'max_ls_iter': 15
    }

    # Objective function wrapper
    objfunc = lambda alpha: _objFuncAlpha(epsilon, alpha, lower_bound, upper_bound)

    # Confine alpha* to this range
    alpha_min = -10
    alpha_max = 2

    # Initialize
    alpha_0 = -2

    # Solve
    alpha_star = newtonsMethodBounded(objfunc, alpha_0, alpha_min, alpha_max, options)
    return alpha_star

def _objFuncAlpha(epsilon, alpha, tau_min, tau_max):
    N = epsilon.size
    
    # Calculate partition function normalization (Z_tilde) via integration
    # integral of exp(-adaptiveLoss)
    integrand = lambda e: np.exp(-_adaptiveLoss(np.array([e]), alpha)[0])
    z_tilde, _ = quad(integrand, tau_min, tau_max)
    
    loss_vals = _adaptiveLoss(epsilon, alpha)
    Lambda = N * np.log(z_tilde) + np.sum(loss_vals)

    # Calculate gradient
    # Integral part of gradient
    integrand_grad = lambda e: -np.exp(-_adaptiveLoss(np.array([e]), alpha)[0]) * \
                               _drho_dalpha(np.array([e]), alpha)[0]
    int_n, _ = quad(integrand_grad, tau_min, tau_max)
    
    drho_vals = _drho_dalpha(epsilon, alpha)
    dLambda_dalpha = (N / z_tilde) * int_n + np.sum(drho_vals)
    
    return Lambda, dLambda_dalpha

def _drho_dalpha(epsilon, alpha):
    # Deal with singularities
    if abs(alpha) < 1e-10:
        return (_drho_dalpha(epsilon, 1e-9) + _drho_dalpha(epsilon, -1e-9)) / 2
    elif abs(alpha - 2) < 1e-10:
        return (_drho_dalpha(epsilon, 2 - 1e-9) + _drho_dalpha(epsilon, 2 + 1e-9)) / 2
    
    b = (epsilon**2) / abs(alpha - 2) + 1
    
    term_1 = (abs(alpha - 2) / alpha) * (b**(alpha/2)) * \
             (0.5 * np.log(b) - (alpha * (epsilon**2) * (alpha - 2)) / (2 * b * abs(alpha - 2)**3))
    
    term_2 = -(abs(alpha - 2) / (alpha**2)) * (b**(alpha/2) - 1)
    
    term_3 = ((alpha - 2) * (b**(alpha/2) - 1)) / (alpha * abs(alpha - 2))
    
    grad_rho = term_1 + term_2 + term_3
    return grad_rho

def _adaptiveLoss(epsilon, alpha):
    if abs(alpha - 2) < 1e-8:
        rho = (epsilon**2) / 2
    elif abs(alpha) < 1e-8:
        rho = np.log((epsilon**2) / 2 + 1)
    elif alpha == float('-inf'):
        rho = 1 - np.exp(-(epsilon**2) / 2)
    else:
        rho = (abs(alpha - 2) / alpha) * \
              (((epsilon**2) / abs(alpha - 2) + 1)**(alpha/2) - 1)
    return rho


def gncParams(rlf, residuals, tau, alpha=None):
    """Initialize GNC parameters"""
    
    # Get function name
    func_name = rlf.__name__.upper()
    
    params = {}
    
        
    if func_name in ['GNC_ADAPT', 'GNC_ADAPT_MOM']:
        params['mu'] = max(1.0 / (2 * np.max(residuals) - 1), 1e-3)
        params['update'] = lambda x, c=None: x * 1.4
        params['converged'] = lambda x: x > 1e3
        
        if alpha is None:
            params['alphaStar'] = getAlphaStar(residuals, -tau, tau)
        else:
            params['alphaStar'] = alpha
        params['tau'] = tau
    return params



def gnc_adapt_mom(residuals, params):
    """GNC weights update for the ADAPT cost function"""
    mu = params['mu']
    alpha_star = params['alphaStar']
    
    # Calculate current alpha based on homotopy
    alpha = (alpha_star * mu + 2) / (mu + 1)
    
    w = np.ones(residuals.shape)
    
    if alpha <= 2:
        # Loop implementation to match MATLAB switch logic
        # (Though vectorized is preferred in Python, this ensures accuracy with original logic)
        for k in range(len(residuals)):
            res_sq = residuals[k]**2
            
            if abs(alpha - 2) < 1e-8:
                w[k] = 1
            elif abs(alpha) < 1e-8:
                w[k] = 1.0 / (0.5 * res_sq + 1)
            elif alpha == float('-inf'):
                w[k] = np.exp(-0.5 * res_sq)
            else:
                w[k] = (res_sq / abs(alpha - 2) + 1)**(alpha/2 - 1)
                
            # Assertion (optional in production, good for debug)
            # assert 0 <= w[k] <= 1.000001, f'weight {w[k]} is wrong!'
            
    else:
        raise ValueError("Invalid mu/alpha value encountered in GNC-ADAPT")
        
    return w


def robustMeanEstimate(data, lossFunc, mu_init, opt_params, params):
    """Robust mean estimation using IRLS"""
    mu = mu_init.copy()
    iteration = 0
    costHistory = []
    
    weights = None
    
    while iteration < opt_params['maxIter']:
        # Compute residuals (squared distances)
        # data: dim x N, mu: dim x 1 -> vecnorm along axis 0
        residuals_vec = np.linalg.norm(data - mu, axis=0)**2
        # Ensure column vector shape for consistency with logic
        residuals = residuals_vec 
        
        # Get weights
        # Check signature logic (some need tau, some don't)
        # In Python, we can check argument count or just try/except, 
        # but based on MATLAB code:
        if lossFunc not in [gnc_adapt_mom]:
            weights = lossFunc(residuals, None) # params ignored
        else:
            # adapt, amb take tau
            weights = lossFunc(residuals, opt_params['tau'])
            
        # Update mean estimate (weighted mean)
        # weights: (N,) -> needs broadcasting for (dim, N)
        w_sum = np.sum(weights)
        if w_sum < 1e-10:
            w_sum = 1e-10
            
        mu_new = np.sum(data * weights, axis=1, keepdims=True) / w_sum
        
        # Compute cost
        currentCost = np.sum(weights * residuals)
        costHistory.append(currentCost)
        
        # Check convergence
        if iteration > 0:
            if np.linalg.norm(mu_new - mu) < opt_params['costThreshold']:
                status = 'Converged'
                break
            if abs(costHistory[-2] - currentCost) < opt_params['costThreshold']:
                status = 'CostConverged'
                break
                
        mu = mu_new
        iteration += 1
        
        if opt_params.get('verbose') and iteration % 10 == 0:
            print(f"  Iter {iteration}: cost = {currentCost:.4e}, error = {np.linalg.norm(mu - params['mu_true']):.4f}")
            
    if iteration >= opt_params['maxIter']:
        status = 'MaxIter'
        
    return {
        'mu_est': mu,
        'iter': iteration,
        'cost': costHistory[-1] if costHistory else 0,
        'costHistory': costHistory,
        'weights': weights,
        'status': status
    } 

def robustMeanEstimateGNC(data, lossFunc, mu_init, opt_params, params):
    """Robust mean estimation using GNC"""
    # Convert to torch if needed
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).float()
    if isinstance(mu_init, np.ndarray):
        mu_init = torch.from_numpy(mu_init).float()
    
    mu = mu_init.clone()
    iteration = 0
    costHistory = []
    gnc_params = {}
    weights = None
    
    while iteration < opt_params['maxIter']:
        # Compute residuals
        residuals = torch.linalg.norm(data - mu, axis=0)**2
        
        # Initialize GNC parameters on first iteration
        if iteration == 0:
            try:
                # Convert to numpy for gncParams if needed
                residuals_np = residuals.cpu().float().numpy() if isinstance(residuals, torch.Tensor) else residuals
                gnc_params = gncParams(lossFunc, residuals_np, opt_params['tau'], None)
            except Exception as e:
                print(f"Failed to initialize GNC params: {e}")
                raise
        
        # Get weights
        residuals_np = residuals.cpu().float().numpy() if isinstance(residuals, torch.Tensor) else residuals
        weights_np = lossFunc(residuals_np, gnc_params)
        weights = torch.from_numpy(weights_np).float().to(data.device) if isinstance(weights_np, np.ndarray) else weights_np
        
        # Update mean
        w_sum = torch.sum(weights)
        if w_sum < 1e-10: w_sum = torch.tensor(1e-10, device=data.device)
        mu_new = torch.sum(data * weights, dim=1, keepdim=True) / w_sum
        
        # Compute cost
        currentCost = torch.sum(weights * residuals).item()
        costHistory.append(currentCost)
        
        # Update GNC parameter mu
        if not gnc_params['converged'](gnc_params['mu']):
            gnc_params['mu'] = gnc_params['update'](gnc_params['mu'], None)
            
        # Check convergence
        if iteration > 0:
            if torch.linalg.norm(mu_new - mu).item() < opt_params['costThreshold']:
                status = 'Converged'
                break
            if abs(costHistory[-2] - currentCost) < opt_params['costThreshold']:
                status = 'CostConverged'
                break
                
        mu = mu_new
        iteration += 1
        
        if opt_params.get('verbose') and iteration % 10 == 0:
            mu_true_tensor = torch.from_numpy(params['mu_true']).float().to(mu.device) if isinstance(params['mu_true'], np.ndarray) else params['mu_true']
            print(f"  Iter {iteration}: cost = {currentCost:.4e}, mu = {gnc_params['mu']:.2e}, error = {torch.linalg.norm(mu - mu_true_tensor).item():.4f}")
            
    if iteration >= opt_params['maxIter']:
        status = 'MaxIter'
        
    return {
        'mu_est': mu,
        'iter': iteration,
        'cost': costHistory[-1] if costHistory else 0,
        'costHistory': costHistory,
        'weights': weights,
        'status': status
    }

def robustMeanEstimateMoM(data, lossFunc, mu_init, opt_params, params):
    """Robust mean estimation using MoM with GNC-ADAPT"""
    # Convert to torch if needed
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).float()
    if isinstance(mu_init, np.ndarray):
        mu_init = torch.from_numpy(mu_init).float()
    
    N = data.shape[1]
    K = max(int(torch.ceil(torch.sqrt(torch.tensor(N, dtype=torch.float))).item()), 3)
    group_size = N // K
    
    if opt_params.get('verbose'):
        print(f"  Using {K} groups, ~{group_size} samples per group")
        
    group_estimates = torch.zeros((params['dim'], K), device=data.device)
    group_costs = []
    group_iters = []
    
    for k in range(K):
        start_idx = k * group_size
        end_idx = N if k == K - 1 else (k + 1) * group_size
        
        group_data = data[:, start_idx:end_idx]
        group_init = torch.mean(group_data, dim=1, keepdim=True)
        
        if opt_params.get('verbose') and k % max(1, K//5) == 0:
            print(f"  Processing group {k+1}/{K}...")
            
        # Call GNC Estimation for group
        res = robustMeanEstimateGNC(group_data, lossFunc, group_init, opt_params, params)
        
        group_estimates[:, k] = res['mu_est'].flatten()
        group_costs.append(res['cost'])
        group_iters.append(res['iter'])
        
    # Median of Means
    mu_est = torch.median(group_estimates, dim=1, keepdim=True)[0]
    
    return mu_est








@dataclass
class Experience:
    """Experience is a batch of data.
    These data should have the the sequence length and number of actions.
    Left padding for sequences is applied.

    Shapes of each tensor:
    sequences: (B, S)
    action_log_probs: (B, A)
    base_action_log_probs: (B, A)
    values: (B, A)
    returns: (B, A)
    advantages: (B, A)
    attention_mask: (B, S)
    action_mask: (B, A)
    kl: (B, A)

    "A" is the number of actions.
    """

    sequences: torch.Tensor
    action_log_probs: torch.Tensor
    base_action_log_probs: torch.Tensor
    values: torch.Tensor
    returns: Optional[torch.Tensor]
    advantages: Optional[torch.Tensor]
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    info: Optional[dict]
    kl: Optional[torch.Tensor] = None

    @torch.no_grad()
    def to_device(self, device: torch.device):
        self.sequences = to(self.sequences, device)
        self.action_log_probs = to(self.action_log_probs, device)
        self.base_action_log_probs = to(self.base_action_log_probs, device)
        self.returns = to(self.returns, device)
        self.advantages = to(self.advantages, device)
        self.values = to(self.values, device)
        self.attention_mask = to(self.attention_mask, device)
        self.action_mask = to(self.action_mask, device)
        self.kl = to(self.kl, device)
        self.info = {key: to(value, device) for key, value in self.info.items()}
        return self

    def pin_memory(self):
        self.sequences = pin_memory(self.sequences)
        self.action_log_probs = pin_memory(self.action_log_probs)
        self.base_action_log_probs = pin_memory(self.base_action_log_probs)
        self.returns = pin_memory(self.returns)
        self.advantages = pin_memory(self.advantages)
        self.values = pin_memory(self.values)
        self.attention_mask = pin_memory(self.attention_mask)
        self.action_mask = pin_memory(self.action_mask)
        self.kl = pin_memory(self.kl)
        self.info = {key: pin_memory(value) for key, value in self.info.items()}
        return self


@dataclass
class Samples:
    """Samples is a batch of data.
    There can be 2 formats to store the samples, batched or packed.
    The batched format means padding is applied to the sequences, while the packed format
    will concatenate the prompt and response without padding.

    Shapes of each tensor, when 2 shapes are shown, the first one is for batched format
        and the second one is for packed format:
    sequences: (B, S) or (1, total_length), the tokens of both prompt and response.
    attention_mask: (B, S) or (1, total_length), the attention mask for sequences.
    action_mask: (B, A) or None, the action (response) mask to show which part of the
        sequence is the response. When the samples are packed, this is None.
        When the samples are not packed, we will use action_mask, so this is an int to
        show the size of action_mask. Otherwise, this is a tensor to show the number of
        actions for each sample.
    packed_seq_lens: None or (B,), the length of each sample in the packed samples.
    response_length: (B,), the number of tokens in the response.
    total_length: (B,), the total number of tokens in the sequences.
    prompts: the prompts used to generate responses
    """

    sequences: torch.Tensor
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    response_length: torch.Tensor
    total_length: torch.Tensor
    prompts: list[str]
    labels: list[str]

    def __init__(
        self,
        sequences=None,
        attention_mask=None,
        action_mask=None,
        response_length=None,
        total_length=None,
        prompts=None,
        labels=None,
        packed_seq_lens=None,
    ):
        self.sequences = sequences
        self.attention_mask = attention_mask
        self.action_mask = action_mask
        self.response_length = response_length
        self.total_length = total_length
        self.prompts = prompts or []
        self.labels = labels or []
        self.packed_seq_lens = packed_seq_lens

    def split(self, split_size: int):
        sequences_list = self.sequences.split(split_size, dim=0)
        attention_mask_list = self.attention_mask.split(split_size, dim=0)
        action_mask_list = self.action_mask.split(split_size, dim=0)
        sample_list = []
        for i, (seq, mask, action_mask) in enumerate(zip(sequences_list, attention_mask_list, action_mask_list)):
            sample = Samples()
            sample.sequences = seq
            sample.attention_mask = mask
            sample.action_mask = action_mask
            sample.response_length = sample.action_mask.float().sum(dim=-1)
            sample.total_length = sample.attention_mask.float().sum(dim=-1)
            sample.prompts = self.prompts[i * split_size : (i + 1) * split_size]
            sample.labels = self.labels[i * split_size : (i + 1) * split_size]
            sample_list.append(sample)
        return sample_list


class RemoteExperienceMaker(ABC):
    def __init__(
        self,
        actor_model_group: ILRRayActorGroup,
        critic_model_group: ILRRayActorGroup,
        reward_model_group: ILRRayActorGroup,
        initial_model_group: ILRRayActorGroup,
        tokenizer_llm1,
        tokenizer_llm2,
        prompt_max_len: int,
        kl_controller_llm1,
        kl_controller_llm2,
        strategy=None,
        remote_rm_url: Union[list[str], str] = None,
        vllm_engines_llm1: List = None,
        vllm_engines_llm2: List = None,
        packing_samples=False,
        **kwargs,
    ):
        super().__init__()

        self.vllm_engines_llm1 = vllm_engines_llm1
        self.vllm_engines_llm2 = vllm_engines_llm2
        self.packing_samples = packing_samples
        self.actor_model_group = actor_model_group
        self.critic_model_group = critic_model_group
        self.reward_model_group = reward_model_group
        self.initial_model_group = initial_model_group
        self.tokenizer_llm1 = tokenizer_llm1
        self.tokenizer_llm2 = tokenizer_llm2
        self.prompt_max_len = prompt_max_len
        self.kl_ctl_llm1 = kl_controller_llm1
        self.kl_ctl_llm2 = kl_controller_llm2
        self.strategy = strategy
        self.advantage_estimator = strategy.args.advantage_estimator
        self.args = strategy.args

        # custom reward func for reinforced finetuning
        self.custom_reward_func = None
        self.remote_rm_url = [remote_rm_url] if isinstance(remote_rm_url, str) else remote_rm_url
        if remote_rm_url and remote_rm_url[0].endswith(".py"):
            print(f"Loading custom `reward_func(queries, prompts, labels)` from {remote_rm_url[0]}")
            import importlib.util

            spec = importlib.util.spec_from_file_location("reward_func", remote_rm_url[0])
            reward_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reward_module)
            self.custom_reward_func = ray.remote(reward_module.reward_func)

    # tokenizer
    def tokenize_fn(self, texts, max_length, padding=True, device=None, llm_mark=None):
        if llm_mark == 'llm1':
            tokenizer = self.tokenizer_llm1
        elif llm_mark == 'llm2':
            tokenizer = self.tokenizer_llm2
        if not padding:
            # when padding is False, return tokenized texts as list
            return tokenizer(
                texts,
                add_special_tokens=False,
                max_length=max_length,
                truncation=True,
            )
        batch = tokenizer(
            texts,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=max_length,
            padding=True,
            truncation=True,
        )
        return {k: v.to(device) for k, v in batch.items()}

    @torch.no_grad()
    def make_experience_list(
        self, all_prompts_llm1: Union[str, List[str]], all_labels_llm1, all_levels_llm1, all_prompts_llm2: Union[str, List[str]], all_labels_llm2, all_levels_llm2, **generate_kwargs
    ) -> List[Experience]:
        """
        Make a list of experience with the micro_rollout_batch_size.

        This method will first calculate the response sequences and rewards for the given prompts.
        Then, if we need certain processing for the rewards or do certain filtering, we can process the rollout as a whole.
        After that, we will calculate the advantages and returns for each experience.
        """
        args = self.strategy.args

#         # vLLM wakeup when vllm_enable_sleep
#         if self.strategy.args.vllm_enable_sleep:
#             from openrlhf.trainer.ray.vllm_engine import batch_vllm_engine_call

#             batch_vllm_engine_call(self.vllm_engines_llm1, "wake_up")
#             batch_vllm_engine_call(self.vllm_engines_llm2, "wake_up")

        rollout_samples_llm1, rollout_samples_llm2 = self.generate_samples(all_prompts_llm1, all_labels_llm1, all_levels_llm1, all_prompts_llm2, all_labels_llm2, all_levels_llm2, **generate_kwargs)

#         # vLLM offload when vllm_enable_sleep
#         if self.strategy.args.vllm_enable_sleep:
#             batch_vllm_engine_call(self.vllm_engines_llm1, "sleep")
#             batch_vllm_engine_call(self.vllm_engines_llm2, "sleep")

        # Make experiences (models forward: logprobs, values, rewards, and kl divergence)
        experiences_llm1 = self.make_experience(rollout_samples_llm1, 'llm1')
        experiences_llm2 = self.make_experience(rollout_samples_llm2, 'llm2')

        # Process experiences (reward shaping, etc.)
        experiences_llm1 = self.compute_advantages_and_returns(experiences_llm1, experiences_llm2, 'llm1')
        experiences_llm2 = self.compute_advantages_and_returns(experiences_llm2, experiences_llm1, 'llm2')
        return experiences_llm1, experiences_llm2

    @torch.no_grad()
    def make_experience(self, samples_list: List[Samples], llm_mark) -> List[Experience]:
        """
        Turn samples into experience by calculating logprobs, values, rewards, and kl divergence.
        """
        if llm_mark == 'llm1':
            tokenizer = self.tokenizer_llm1
        elif llm_mark == 'llm2':
            tokenizer = self.tokenizer_llm2
        start_time = time.time()
        logger.info(f"🚀 Starting experience making with {len(samples_list[0].sequences) * len(samples_list)} batches")

        args = self.strategy.args
        device = "cpu"
        experiences = []

        # Extract all information from samples in one pass
        # Convert samples into lists of tensors and metadata for batch processing
        sequences_list = [s.sequences for s in samples_list]
        attention_mask_list = [s.attention_mask for s in samples_list]
        action_mask_list = [s.action_mask for s in samples_list]
        prompts_list = [p for s in samples_list for p in s.prompts]
        labels_list = [l for s in samples_list for l in s.labels]

        # Batch call reward model
        r_refs = None
        if not self.remote_rm_url:
            sequences_reward_list = [tokenizer.batch_decode(seq, skip_special_tokens=True) for seq in sequences_list]

            r_refs = self.reward_model_group.async_run_method_batch(
                method_name="forward",
                sequences=sequences_reward_list,
                attention_mask=attention_mask_list,
                pad_sequence=[True] * len(samples_list),
            )
        else:
            queries_list = sum(
                [self.tokenizer.batch_decode(seq, skip_special_tokens=False) for seq in sequences_list], []
            )

            if self.custom_reward_func:
                # Let Ray automatically distribute the workload across available resources
                batch_size = self.strategy.args.micro_rollout_batch_size
                num_chunks = (len(queries_list) + batch_size - 1) // batch_size
                r_refs = []
                for i in range(num_chunks):
                    start_idx = i * batch_size
                    end_idx = min((i + 1) * batch_size, len(queries_list))
                    r = self.custom_reward_func.remote(
                        queries_list[start_idx:end_idx],
                        prompts_list[start_idx:end_idx],
                        labels_list[start_idx:end_idx],
                    )
                    r_refs.append(r)
            else:
                # Distribute data across different remote reward function servers
                num_servers = len(self.remote_rm_url)
                batch_size = (len(queries_list) + num_servers - 1) // num_servers
                r_refs = []
                for i in range(num_servers):
                    start_idx = i * batch_size
                    end_idx = min((i + 1) * batch_size, len(queries_list))
                    rm = self.remote_rm_url[i]
                    r = remote_rm_fn_ray.remote(
                        rm,
                        queries=queries_list[start_idx:end_idx],
                        prompts=prompts_list[start_idx:end_idx],
                        labels=labels_list[start_idx:end_idx],
                    )
                    r_refs.append(r)

        # Sync to avoid GPU OOM when colocate models
        if args.colocate_all_models and not self.remote_rm_url:
            ray.get(r_refs)
            ray.get(self.reward_model_group.async_run_method(method_name="empty_cache"))

        # Batch call actor model
        action_log_probs_ref = self.actor_model_group.async_run_method_batch(
            method_name="forward",
            sequences=sequences_list,
            action_mask=action_mask_list,
            attention_mask=attention_mask_list,
            llm_mark=[llm_mark] * len(samples_list),
        )

        # Sync to avoid GPU OOM when colocate models
        if args.colocate_all_models or args.colocate_actor_ref:
            ray.get(action_log_probs_ref)
            ray.get(self.actor_model_group.async_run_method(method_name="empty_cache"))

        # Batch call critic model
        if self.critic_model_group is not None:
            if args.colocate_critic_reward and not self.remote_rm_url:
                ray.get(r_refs)
                ray.get(self.reward_model_group.async_run_method(method_name="empty_cache"))

            
            value_ref = self.critic_model_group.async_run_method_batch(
                method_name="forward",
                sequences=sequences_list,
                action_mask=action_mask_list,
                attention_mask=attention_mask_list,
            )
            if args.colocate_all_models or args.colocate_critic_reward:
                ray.get(value_ref)
                ray.get(self.critic_model_group.async_run_method(method_name="empty_cache"))
        else:
            value_ref = ray.put([[None]] * (len(samples_list) * args.ring_attn_size * args.ds_tensor_parallel_size))

        # Batch call initial model
        if self.initial_model_group is not None:
            base_action_log_probs_ref = self.initial_model_group.async_run_method_batch(
                method_name="forward",
                sequences=sequences_list,
                action_mask=action_mask_list,
                attention_mask=attention_mask_list,
                llm_mark=[llm_mark] * len(samples_list),
            )

            if args.colocate_all_models or args.colocate_actor_ref:
                ray.get(base_action_log_probs_ref)
                ray.get(self.initial_model_group.async_run_method(method_name="empty_cache"))
        else:
            base_action_log_probs_ref = ray.put(
                [[None]] * (len(samples_list) * args.ring_attn_size * args.ds_tensor_parallel_size)
            )

        # Wait for all remote calls to complete and flatten the results
        # Note: the results duplicated ring_attn_size * ds_tensor_parallel_size times
        duplicate_factor = args.ring_attn_size * args.ds_tensor_parallel_size
        action_log_probs_list = sum(ray.get(action_log_probs_ref)[::duplicate_factor], [])
        base_action_log_probs_list = sum(ray.get(base_action_log_probs_ref)[::duplicate_factor], [])
        value_list = sum(ray.get(value_ref)[::duplicate_factor], [])
        rewards_list = ray.get(r_refs)
        if self.remote_rm_url is None:
            rewards_list = sum(rewards_list[::duplicate_factor], [])
        else:
            rewards_list = torch.cat(rewards_list, dim=0).chunk(len(samples_list))

        assert (
            len(samples_list)
            == len(action_log_probs_list)
            == len(base_action_log_probs_list)
            == len(value_list)
            == len(rewards_list)
        ), f"len(samples_list): {len(samples_list)}, len(action_log_probs_list): {len(action_log_probs_list)}, len(base_action_log_probs_list): {len(base_action_log_probs_list)}, len(value_list): {len(value_list)}, len(rewards_list): {len(rewards_list)}"

        # Process results for each sample
        for i, (samples, action_log_probs, base_action_log_probs, value, rewards) in enumerate(
            zip(samples_list, action_log_probs_list, base_action_log_probs_list, value_list, rewards_list)
        ):
            if (self.initial_model_group is not None) and (not args.use_kl_loss):
                kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.strategy.args.kl_estimator,
                )
            else:
                kl = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)
            kl_mean = masked_mean(kl, samples.action_mask, dim=-1)

            sequences = samples.sequences
            attention_mask = samples.attention_mask

            if not args.use_kl_loss:
                base_action_log_probs = None

            info = {
                "kl": kl_mean,
                "reward": rewards,
                "response_length": samples.response_length,
                "total_length": samples.total_length,
            }

            experience = Experience(
                sequences,
                action_log_probs,
                base_action_log_probs,
                value,
                None,
                None,
                attention_mask,
                samples.action_mask,
                info,
                kl,
            )

            experiences.append(experience)

        end_time = time.time()
        duration = end_time - start_time
        time_str = str(timedelta(seconds=duration)).split(".")[0]
        logger.info(f"✨ Experience making completed in {time_str}")
        return experiences

    @torch.no_grad()
    def compute_advantages_and_returns(
        self, experiences: List[Experience], experiences_llm2: List[Experience], llm_mark, **kwargs
    ) -> Tuple[List[Experience], List[torch.Tensor]]:
        """
        Process experiences, this can be used to filter out some experiences or do some processing on the rewards.

        Output:
        - experiences: List of Experience
        - rewards: List of rewards
        """
        args = self.strategy.args

        # get rewards from experiences
        rewards = [experience.info["reward"] for experience in experiences]
        rewards_llm2 = [experience.info["reward"] for experience in experiences_llm2]

        # reward shaping
        if args.advantage_estimator == "rloo":
            rewards = torch.cat(rewards).reshape(-1, args.n_samples_per_prompt)
            baseline = (rewards.sum(-1, keepdim=True) - rewards) / (args.n_samples_per_prompt - 1)
            rewards = rewards - baseline
            rewards = rewards.reshape(-1).chunk(len(experiences))
        elif args.advantage_estimator in ["reinforce_baseline", "dr_grpo"]:
            # REINFORCE++-baseline and Dr. GRPO removed the `/std` in GRPO as `/ std` is not needed in RL variance reduction theory.
            # And `k3 KL` has a larger variance than `k1 KL` under a categorical distribution.
            rewards = torch.cat(rewards).reshape(-1, args.n_samples_per_prompt)
            rewards = rewards - rewards.mean(-1, keepdim=True)
            rewards = rewards.reshape(-1).chunk(len(experiences))
        elif args.advantage_estimator == "group_norm":
            rewards = torch.cat(rewards).reshape(-1, args.n_samples_per_prompt)
            rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
            rewards = rewards.reshape(-1).chunk(len(experiences))
        elif args.advantage_estimator == "ilr":
            rewards = torch.cat(rewards).reshape(-1, args.n_samples_per_prompt)
            
            # 设置实际参数
            params = {}
            params['dim'] = rewards.shape[0]  # 实际的prompt数量
            params['mu_true'] = rewards.mean(dim=1, keepdim=True)  # 用于GNC内部误差计算（可选）
            
            opt_params = {
                'maxIter': 50,
                'tau': 3.0,  # 根据你的数据特性调整
                'costThreshold': 1e-6,
                'verbose': False  # 关闭调试输出
            }
            
            # 计算稳健均值（使用torch操作）
            mu_init = rewards.mean(dim=1, keepdim=True)
            robust_mean = robustMeanEstimateMoM(rewards, gnc_adapt_mom, mu_init, opt_params, params)
            
            # 计算稳健标准差
            mad = (rewards - robust_mean).abs().median(dim=-1, keepdim=True).values
            robust_std = 1.4826 * mad
            
            # 归一化
            rewards = (rewards - robust_mean) / (robust_std + 1e-9)
            rewards = rewards.reshape(-1).chunk(len(experiences))

        if llm_mark == 'llm1':
            kl_ctl = self.kl_ctl_llm1
        elif llm_mark == 'llm2':
            kl_ctl = self.kl_ctl_llm2

        # calculate return and advantages
        for experience, reward in zip(experiences, rewards):
            reward = compute_reward(
                reward,
                kl_ctl.value,
                experience.kl,
                action_mask=experience.action_mask,
                reward_clip_range=args.reward_clip_range,
            )

            if self.advantage_estimator == "gae":
                experience.advantages, experience.returns = self.get_advantages_and_returns(
                    experience.values,
                    reward,
                    experience.action_mask,
                    args.gamma,
                    args.lambd,
                )
            elif self.advantage_estimator in ["reinforce", "rloo", "reinforce_baseline", "group_norm", "dr_grpo", "ilr"]:
                if args.gamma != 1.0 and self.advantage_estimator in [
                    "rloo",
                    "reinforce_baseline",
                    "group_norm",
                    "dr_grpo",
                    "ilr",
                ]:
                    logger.warning("gamma is set to 1.0 for rloo, reinforce_baseline, and group_norm")
                    args.gamma = 1.0

                experience.returns = self.get_cumulative_returns(
                    reward,
                    experience.action_mask,
                    args.gamma,
                )
                experience.advantages = deepcopy(experience.returns)
            else:
                raise Exception(f"Unkown advantage_estimator {self.advantage_estimator}")

            # calculate the return info.
            return_sums = reward.sum(dim=-1)
            experience.info["return"] = return_sums
            # remove unnecessary info
            experience.kl = None

        # Normalize advantages across all experiences
        if self.args.advantage_estimator not in ["group_norm", "dr_grpo","ilr"]:
            all_advantages = []
            all_action_masks = []
            for exp in experiences:
                all_advantages.append(exp.advantages)
                all_action_masks.append(exp.action_mask)

            advantages_vector = zero_pad_sequences(all_advantages).float().flatten()
            action_masks_vector = zero_pad_sequences(all_action_masks).flatten()
            num_actions = action_masks_vector.sum()

            # mean
            mean = (advantages_vector * action_masks_vector).sum() / num_actions
            # std
            if not self.args.no_advantage_std_norm:
                var = ((advantages_vector - mean).pow(2) * action_masks_vector).sum() / num_actions
                rstd = var.clamp(min=1e-8).rsqrt()
            else:
                rstd = 1

            # Apply normalization to each experience
            for exp in experiences:
                exp.advantages = (exp.advantages - mean) * rstd

        return experiences

    @torch.no_grad()
    def get_advantages_and_returns(
        self,
        values: torch.Tensor,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
        lambd: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Function that computes advantages and returns from rewards and values.
        Calculated as in the original PPO paper: https://arxiv.org/abs/1707.06347
        Note that rewards may include a KL divergence loss term.

        Advantages looks like this:
        Adv1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
              - V1 + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Returns looks like this:
        Ret1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
                   + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Input:
        - values: Tensor of shape (batch_size, response_size)
        - rewards: Tensor of shape (batch_size, response_size)

        Output:
        - advantages: Tensor of shape (batch_size, response_size)
        - returns: Tensor of shape (batch_size, response_size)
        """
        lastgaelam = 0
        advantages_reversed = []
        response_length = rewards.size(1)

        # Mask invalid responses
        if action_mask is not None:
            values = action_mask * values
            rewards = action_mask * rewards

        for t in reversed(range(response_length)):
            nextvalues = values[:, t + 1] if t < response_length - 1 else 0.0
            delta = rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lambd * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values
        return advantages.detach(), returns

    @torch.no_grad()
    def get_cumulative_returns(
        self,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Function that computes advantages and returns from rewards using REINFORCE.
        REINFORCE uses cumulative returns without the GAE (Generalized Advantage Estimation).

        Input:
        - rewards: Tensor of shape (batch_size, response_size)
        - action_mask: Tensor of shape (batch_size, response_size), binary mask
        - gamma: discount factor

        Output:
        - returns: Tensor of shape (batch_size, response_size)
        """
        response_length = rewards.size(1)
        returns = torch.zeros_like(rewards)
        cumulative_return = torch.zeros(rewards.size(0), device=rewards.device)

        # Mask invalid responses if action_mask is provided
        if action_mask is not None:
            rewards = action_mask * rewards

        # Calculate returns by accumulating discounted rewards
        for t in reversed(range(response_length)):
            cumulative_return = rewards[:, t] + gamma * cumulative_return
            returns[:, t] = cumulative_return

        return returns

    @torch.no_grad()
    def generate_samples(self, all_prompts_llm1: List[str], all_labels_llm1, all_levels_llm1, all_prompts_llm2: List[str], all_labels_llm2, all_levels_llm2, **generate_kwargs) -> List[Samples]:
        """
        Generate samples and return in batches.

        When not using vllm, we will fallback to the default implementation,
        in which actor will be used to generate samples.
        """
        if self.vllm_engines_llm1 is None:
            return self._generate_with_hf(all_prompts, all_labels, **generate_kwargs)

        # vLLM generation
        return self._generate_vllm(all_prompts_llm1, all_labels_llm1, all_levels_llm1, all_prompts_llm2, all_labels_llm2, all_levels_llm2, **generate_kwargs)

    @torch.no_grad()
    def _generate_with_hf(self, all_prompts: List[str], all_labels, **generate_kwargs) -> List[Samples]:
        raise NotImplementedError("HF generation is not implemented yet")

    def IRF(self, difficulty, model1_ability, model2_ability, limbda=0.5):
        """
        [已废弃] 该函数已不再使用。之前用于根据IRT理论判断竞争/合作模式。
        现在采用统一的三阶段交互方式，不再区分竞争和合作。
        """
        model1_pcan = 1 / (1 + math.exp(-1.7 * (model1_ability - difficulty)))
        model2_pcan = 1 / (1 + math.exp(-1.7 * (model2_ability - difficulty)))
        pcan = (model1_pcan + model2_pcan) / 2
        pcannot = 1 - pcan
        result = limbda * pcan - (1-limbda) * pcannot
        if result > 0:
            return 'competition'
        else:
            return 'cooperation'

    def generate_with_input(self, llms, all_prompts, sampling_params, llm_mark):
        if llm_mark == 'llm1':
            all_prompts = self.tokenizer_llm1.apply_chat_template(all_prompts, tokenize=False, add_generation_prompt=True)
        elif llm_mark == 'llm2':
            all_prompts = self.tokenizer_llm2.apply_chat_template(all_prompts, tokenize=False, add_generation_prompt=True)
        all_prompt_token_ids = self.tokenize_fn(all_prompts, self.prompt_max_len, padding=False, llm_mark=llm_mark)["input_ids"]
        
        # vLLM wakeup when vllm_enable_sleep
        if self.strategy.args.vllm_enable_sleep:
            batch_vllm_engine_call(llms, "wake_up")

        # Distribute requests to engines and collect responses to outputs
        refs = []
        batch_size = (len(all_prompt_token_ids) + len(llms) - 1) // len(llms)
        for i, llm in enumerate(llms):
            prompt_token_ids = all_prompt_token_ids[i * batch_size : (i + 1) * batch_size]
            refs.append(llm.add_requests.remote(0, sampling_params=sampling_params, prompt_token_ids=prompt_token_ids))
        ray.get(refs)

        # Retrieve and combine results from all outputs
        all_output_refs = []
        for i, llm in enumerate(llms):
            all_output_refs.append(llm.get_responses.remote(0))
        all_outputs = sum(ray.get(all_output_refs), [])
        
        # vLLM offload when vllm_enable_sleep
        if self.strategy.args.vllm_enable_sleep:
            batch_vllm_engine_call(llms, "sleep")
        return all_outputs

#     def generate_with_input(self, llm1s, all_prompts_llm1, llm2s, all_prompts_llm2, sampling_params):
#         all_prompts_llm1 = self.tokenizer_llm1.apply_chat_template(all_prompts_llm1, tokenize=False, add_generation_prompt=True)
#         all_prompts_llm2 = self.tokenizer_llm2.apply_chat_template(all_prompts_llm2, tokenize=False, add_generation_prompt=True)
#         all_prompt_token_ids_llm1 = self.tokenize_fn(all_prompts_llm1, self.prompt_max_len, padding=False, llm_mark='llm1')["input_ids"]
#         all_prompt_token_ids_llm2 = self.tokenize_fn(all_prompts_llm2, self.prompt_max_len, padding=False, llm_mark='llm2')["input_ids"]

#         # Distribute requests to engines and collect responses to outputs
#         refs = []
#         batch_size = (len(all_prompt_token_ids_llm1) + len(llm1s) - 1) // len(llm1s)
#         for i, llm in enumerate(llm1s):
#             prompt_token_ids_llm1 = all_prompt_token_ids_llm1[i * batch_size : (i + 1) * batch_size]
#             refs.append(llm.add_requests.remote(0, sampling_params=sampling_params, prompt_token_ids=prompt_token_ids_llm1))
#         for i, llm in enumerate(llm2s):
#             prompt_token_ids_llm2 = all_prompt_token_ids_llm2[i * batch_size : (i + 1) * batch_size]
#             refs.append(llm.add_requests.remote(0, sampling_params=sampling_params, prompt_token_ids=prompt_token_ids_llm2))
#         ray.get(refs)

#         # Retrieve and combine results from all outputs
#         all_output_refs = []
#         for i, llm in enumerate(llm1s):
#             all_output_refs.append(llm.get_responses.remote(0))
#         for i, llm in enumerate(llm2s):
#             all_output_refs.append(llm.get_responses.remote(0))
#         all_outputs = sum(ray.get(all_output_refs), [])
#         all_outputs_llm1 = all_outputs[:len(all_outputs)//2]
#         all_outputs_llm2 = all_outputs[len(all_outputs)//2:]
# #         print('1'*50)
# #         print(len(all_outputs_llm1), len(all_outputs_llm2))
#         return all_outputs_llm1, all_outputs_llm2

    def process_sample_list(self, all_outputs, all_prompts, all_labels, args, llm_mark):
        if llm_mark == 'llm1':
            pad_token_id, eos_token_id = self.tokenizer_llm1.pad_token_id, self.tokenizer_llm1.eos_token_id
            tokenizer = self.tokenizer_llm1
        elif llm_mark == 'llm2':
            pad_token_id, eos_token_id = self.tokenizer_llm2.pad_token_id, self.tokenizer_llm2.eos_token_id
            tokenizer = self.tokenizer_llm2
        
        samples_list = []
        # Group outputs by micro_rollout_batch_size
        for i in range(0, len(all_outputs), args.micro_rollout_batch_size):
            batch_outputs = all_outputs[i : i + args.micro_rollout_batch_size]
            batch_prompts = all_prompts[i : i + args.micro_rollout_batch_size]
            batch_labels = all_labels[i : i + args.micro_rollout_batch_size]

            # Calculate max lengths for this batch only
            batch_max_input_len_list = []
            for prompt in batch_prompts:
                # left padding input
                prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                input_prompt_token_ids = self.tokenize_fn(prompt, self.prompt_max_len, padding=False, llm_mark=llm_mark)["input_ids"]
                batch_max_input_len_list.append(len(input_prompt_token_ids))

            batch_max_input_len = max(batch_max_input_len_list)
            batch_max_output_len = max(len(output.outputs[0].token_ids) for output in batch_outputs)

            sequences = []
            for output, prompt in zip(batch_outputs, batch_prompts):
                # left padding input
                prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                input_prompt_token_ids = self.tokenize_fn(prompt, self.prompt_max_len, padding=False, llm_mark=llm_mark)["input_ids"]
                input_len = len(input_prompt_token_ids)
                input_ids = [pad_token_id] * (batch_max_input_len - input_len) + list(input_prompt_token_ids)

                # right padding output
                output_len = len(output.outputs[0].token_ids)
                output_ids = list(output.outputs[0].token_ids) + [pad_token_id] * (batch_max_output_len - output_len)

                # concat input and output
                sequences.append(input_ids + output_ids)

            sequences = torch.tensor(sequences)
            # print(eos_token_id, pad_token_id)
            sequences, attention_mask, action_mask = process_sequences(
                sequences, batch_max_input_len, eos_token_id, pad_token_id
            )
            sequences = sequences.to("cpu")
            attention_mask = attention_mask.to("cpu")
            action_mask = action_mask.to("cpu")
            response_length = action_mask.float().sum(dim=-1)
            total_length = attention_mask.float().sum(dim=-1)

            rollout_samples = Samples(
                sequences=sequences,
                attention_mask=attention_mask,
                action_mask=action_mask,
                response_length=response_length,
                total_length=total_length,
                prompts=batch_prompts,
                labels=batch_labels,
            )
            samples_list.append(rollout_samples)

        return samples_list



    def _generate_vllm(self, all_prompts_llm1_input, all_labels_llm1_input, all_levels_llm1, all_prompts_llm2_input, all_labels_llm2_input, all_levels_llm2, **kwargs) -> List[Samples]:
        from vllm import SamplingParams

        llms_1 = self.vllm_engines_llm1
        llms_2 = self.vllm_engines_llm2
        args = self.strategy.args

        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.5),
            top_p=kwargs.get("top_p", 1.0),
            top_k=kwargs.get("top_k", -1),
            max_tokens=kwargs.get("max_new_tokens", 2048),
            min_tokens=kwargs.get("min_new_tokens", 1),
            skip_special_tokens=kwargs.get("skip_special_tokens", False),
            include_stop_str_in_output=True,
        )

        # Expand prompt list based on the number of samples per prompt
        n_samples_per_prompt = kwargs.pop("n_samples_per_prompt", args.n_samples_per_prompt)
        all_prompts_llm1=[]
        all_labels_llm1=[]
        all_prompts_llm2=[]
        all_labels_llm2=[]
        all_prompts_llm1_output=sum([[[{"role": "user", "content": prompt_input}]] * args.n_samples_per_prompt for prompt_input in all_prompts_llm1_input], [])
        all_prompts_llm2_output=sum([[[{"role": "user", "content": prompt_input}]] * args.n_samples_per_prompt for prompt_input in all_prompts_llm2_input], [])

        # 简化的交互提示模板（统一使用，不区分竞争和合作）
        interaction_prompts = {
            "Idea_sharing": 
                '''Question: {question}
                Please reasoning step by step, and put your final answer within \\boxed{{}}. Use English to output your content.''',

            "Idea_evaluation": 
                '''Other Agent's Solution: {ideas}
                Analyze the other agent's solution, identify the strengths and weaknesses of their reasoning approach. Use English to output your content.''',

            "Idea_refinement": 
                '''Based on the above analysis, give an updated answer to Original Question: {question}. Please reasoning step by step, and put your final answer within \\boxed{{}}. Use English to output your content.'''
        }

        # 阶段1: 独立输出答案 (Idea sharing)
        for i, prompt in enumerate(all_prompts_llm1_input):
            for j in range(args.n_samples_per_prompt):
                all_prompts_llm1 += [[{"role": "user", "content": interaction_prompts["Idea_sharing"].format(question=prompt)}]]
        for label in all_labels_llm1_input:
            for _ in range(args.n_samples_per_prompt):
                all_labels_llm1 += [label]
        for i, prompt in enumerate(all_prompts_llm2_input):
            for j in range(args.n_samples_per_prompt):
                all_prompts_llm2 += [[{"role": "user", "content": interaction_prompts["Idea_sharing"].format(question=prompt)}]]
        for label in all_labels_llm2_input:
            for _ in range(args.n_samples_per_prompt):
                all_labels_llm2 += [label] 
            

        initial_output_llm1 = self.generate_with_input(llms_1, all_prompts_llm1, sampling_params, 'llm1')
        initial_output_llm2 = self.generate_with_input(llms_2, all_prompts_llm2, sampling_params, 'llm2')
        assert len(initial_output_llm1) == len(initial_output_llm2)
        
        if args.interaction =='one':
            samples_list_llm1 = self.process_sample_list(initial_output_llm1, all_prompts_llm1_output, all_labels_llm1, args, 'llm1')
            samples_list_llm2 = self.process_sample_list(initial_output_llm2, all_prompts_llm2_output, all_labels_llm2, args, 'llm2')

            return samples_list_llm1, samples_list_llm2
            
        elif args.interaction =='idea':
            # 阶段2: 评价对方的答案 (Idea evaluation)
            for i in range(len(initial_output_llm1)):
                ideas_llm1 = initial_output_llm1[i].outputs[0].text
                ideas_llm2 = initial_output_llm2[i].outputs[0].text
                all_prompts_llm1[i].append({'role': 'assistant', 'content': ideas_llm1})
                all_prompts_llm1[i].append({'role': 'user', 'content': interaction_prompts["Idea_evaluation"].format(ideas=ideas_llm2)})
                all_prompts_llm2[i].append({'role': 'assistant', 'content': ideas_llm2})
                all_prompts_llm2[i].append({'role': 'user', 'content': interaction_prompts["Idea_evaluation"].format(ideas=ideas_llm1)})

            evaluation_llm1 = self.generate_with_input(llms_1, all_prompts_llm1, sampling_params, 'llm1')
            evaluation_llm2 = self.generate_with_input(llms_2, all_prompts_llm2, sampling_params, 'llm2')
            assert len(evaluation_llm1) == len(evaluation_llm2)


            # 阶段3: 根据评价重新输出答案 (Idea refinement)
            for i in range(len(evaluation_llm1)):
                question_idx = i // args.n_samples_per_prompt
                eval_llm1 = evaluation_llm1[i].outputs[0].text
                eval_llm2 = evaluation_llm2[i].outputs[0].text
                all_prompts_llm1[i].append({'role': 'assistant', 'content': eval_llm1})
                all_prompts_llm1[i].append({'role': 'user', 'content': interaction_prompts["Idea_refinement"].format(question=all_prompts_llm1_input[question_idx])})
                all_prompts_llm2[i].append({'role': 'assistant', 'content': eval_llm2})
                all_prompts_llm2[i].append({'role': 'user', 'content': interaction_prompts["Idea_refinement"].format(question=all_prompts_llm2_input[question_idx])})

            all_outputs_llm1 = self.generate_with_input(llms_1, all_prompts_llm1, sampling_params, 'llm1')
            all_outputs_llm2 = self.generate_with_input(llms_2, all_prompts_llm2, sampling_params, 'llm2')
            assert len(all_outputs_llm1) == len(all_outputs_llm2)

            # 直接使用第三阶段的答案，不进行oracle选择
            # all_prompts_llm1/llm2 包含完整的三阶段对话历史（5条消息：user1, assistant1, user2, assistant2, user3）
            # all_outputs_llm1/llm2 是第三阶段的输出（assistant3）
            # 这样在计算重要性采样时，会基于完整的三阶段对话序列，action_mask只标记第三阶段的输出
            samples_list_llm1 = self.process_sample_list(all_outputs_llm1, all_prompts_llm1, all_labels_llm1, args, 'llm1')
            samples_list_llm2 = self.process_sample_list(all_outputs_llm2, all_prompts_llm2, all_labels_llm2, args, 'llm2')

            return samples_list_llm1, samples_list_llm2

