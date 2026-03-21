import logging
import os
import socket
from typing import Dict, Optional, Type

import ray
import torch
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from tqdm import tqdm
from openrlhf.utils import get_tokenizer
from openrlhf.models import ilr_Actor, get_llm_for_sequence_regression
from openrlhf.trainer.ray.utils import ray_noset_visible_devices
from openrlhf.utils.deepspeed import ILRDeepspeedStrategy


class ILR_DistributedTorchRayActor:
    def __init__(self, world_size, rank, master_addr, master_port):
        logging.basicConfig(
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.INFO,
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._world_size = world_size
        self._rank = rank
        self._master_addr = master_addr if master_addr else self._get_current_node_ip()
        self._master_port = master_port if master_port else self._get_free_port()
        os.environ["MASTER_ADDR"] = self._master_addr
        os.environ["MASTER_PORT"] = str(self._master_port)
        os.environ["WORLD_SIZE"] = str(self._world_size)
        os.environ["RANK"] = str(self._rank)
        # NOTE: Ray will automatically set the *_VISIBLE_DEVICES
        # environment variable for each actor, unless
        # RAY_EXPERIMENTAL_NOSET_*_VISIBLE_DEVICES is set, so
        # set local rank to 0 when the flag is not applicable.
        os.environ["LOCAL_RANK"] = str(ray.get_gpu_ids()[0]) if ray_noset_visible_devices() else "0"

    @staticmethod
    def _get_current_node_ip():
        address = ray._private.services.get_node_ip_address()
        # strip ipv6 address
        return address.strip("[]")

    @staticmethod
    def _get_free_port():
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def get_master_addr_port(self):
        return self._master_addr, self._master_port


class ILR_BasePPORole(ILR_DistributedTorchRayActor):
    def _setup_distributed(self, strategy: ILRDeepspeedStrategy):
        # configure strategy
        self.strategy = strategy
        strategy.setup_distributed()

    def init_model_from_pretrained(self, *args, **kwargs):
        raise NotImplementedError()

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def execute_batch(self, method_name: str, all_data, start_idx, end_idx):
        """Process input data by calling specified function for each item in the lists.

        Args:
            method_name (str): Name of the function to execute
            kwargs: Reference to the chunk of data to process

        Returns:
            List[Any]: List of results from function execution
        """

        # Get the first parameter to determine list length
        kwargs = {key: value[start_idx:end_idx] for key, value in all_data.items()}
        first_param = next(iter(kwargs.values()))
        list_length = len(first_param)

        # Verify all parameters have same length
        for param_name, param_value in kwargs.items():
            if param_name != 'llm_mark':
                if len(param_value) != list_length:
                    raise ValueError(f"Parameter {param_name} has length {len(param_value)}, expected {list_length}")

        # Get the function to execute
        func = getattr(self, method_name)
        if not callable(func):
            raise ValueError(f"Function {method_name} is not callable")

        results = []
        for i in tqdm(range(list_length), desc=f"{method_name}", disable=not self.strategy.is_rank_0()):
            # Create kwargs for single item
            sample_kwargs = {param_name: param_value[i] for param_name, param_value in kwargs.items()}

            result = func(**sample_kwargs)
            results.append(result)

        return results


@ray.remote(num_gpus=1)
class ILR_ReferenceModelRayActor(ILR_BasePPORole):
    def init_model_from_pretrained(self, strategy: ILRDeepspeedStrategy, pretrain_llm1, pretrain_llm2):
        self._setup_distributed(strategy)
        model_llm1 = ilr_Actor(
            pretrain_llm1,
            use_flash_attention_2=strategy.args.flash_attn,
            bf16=strategy.args.bf16,
            load_in_4bit=strategy.args.load_in_4bit,
            ds_config=strategy.get_ds_eval_config(offload=strategy.args.ref_reward_offload),
            packing_samples=strategy.args.packing_samples,
            temperature=strategy.args.temperature,
            use_liger_kernel=strategy.args.use_liger_kernel,
        )
        strategy.print(model_llm1)

        if strategy.args.ref_reward_offload:
            model._offload = True

        self.model_llm1 = self.strategy.prepare(model_llm1, is_rlhf=True)
        self.model_llm1.eval()

        model_llm2 = ilr_Actor(
            pretrain_llm2,
            use_flash_attention_2=strategy.args.flash_attn,
            bf16=strategy.args.bf16,
            load_in_4bit=strategy.args.load_in_4bit,
            ds_config=strategy.get_ds_eval_config(offload=strategy.args.ref_reward_offload),
            packing_samples=strategy.args.packing_samples,
            temperature=strategy.args.temperature,
            use_liger_kernel=strategy.args.use_liger_kernel,
        )
        strategy.print(model_llm2)

        if strategy.args.ref_reward_offload:
            model._offload = True

        self.model_llm2 = self.strategy.prepare(model_llm2, is_rlhf=True)
        self.model_llm2.eval()

    def forward(
        self,
        sequences: torch.LongTensor,
        action_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_output=False,
        packed_seq_lens: Optional[list[int]] = None,
        llm_mark=None,
    ) -> torch.Tensor:
        device = torch.cuda.current_device()
        if llm_mark =='llm1':
            model = self.model_llm1
        elif llm_mark == 'llm2':
            model = self.model_llm2
        with torch.no_grad():
            log_probs = model(
                sequences.to(device),
                action_mask.to(device),
                attention_mask.to(device),
                ring_attn_group=self.strategy.ring_attn_group,
                packed_seq_lens=packed_seq_lens,
            )
        return log_probs.to("cpu")


@ray.remote(num_gpus=1)
class ILR_RewardModelRayActor(ILR_BasePPORole):
    def init_model_from_pretrained(self, strategy: ILRDeepspeedStrategy, pretrain, reward_mark):
        self._setup_distributed(strategy)
        model = get_llm_for_sequence_regression(
            pretrain,
            "reward",
            normalize_reward=strategy.args.normalize_reward,
            use_flash_attention_2=strategy.args.flash_attn,
            bf16=strategy.args.bf16,
            load_in_4bit=strategy.args.load_in_4bit,
            ds_config=strategy.get_ds_eval_config(offload=strategy.args.ref_reward_offload),
            value_head_prefix=strategy.args.value_head_prefix,
            packing_samples=strategy.args.packing_samples,
        )
        strategy.print(model)
        strategy.print("reward normalization status: {}".format(strategy.args.normalize_reward))
        strategy.print("mean: {}, std {}".format(model.mean, model.std))

        if strategy.args.ref_reward_offload:
            model._offload = True

        self.model = self.strategy.prepare(model, is_rlhf=True)
        self.model.eval()
        
        self.tokenizer = get_tokenizer(
            pretrain, model, "left", strategy, use_fast=not strategy.args.disable_fast_tokenizer
        )
        self.reward_mark = reward_mark
        self.args = strategy.args


    def forward(
        self,
        sequences: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        packed_seq_lens=None,
        pad_sequence=False,
    ) -> torch.Tensor:

        device = torch.cuda.current_device()
        solutions = [sequence.split('assistant\n')[-1].strip() for sequence in sequences]
        questions = [sequence.split('assistant\n')[0].split('\nuser')[-1] for sequence in sequences]
        reward_sequences = []
        for question, solution in zip(questions, solutions):
            reward_sequences.append(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": solution}
                ]
            )
        reward_sequences = self.tokenizer.apply_chat_template(
            reward_sequences, 
            tokenize=False, 
            add_generation_prompt=False
        )
        # print(reward_sequences[:2])
        reward_sequences = self.tokenizer(
            reward_sequences,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=self.args.generate_max_len,
            padding=True,
            truncation=True,
        )

        reward_sequences = {k: v.to(device) for k, v in reward_sequences.items()}
        
        if self.reward_mark == 'AceMath':
            with torch.no_grad():
                reward = self.model(self.model.module,
                    reward_sequences['input_ids'].to(device),
                    reward_sequences['attention_mask'].to(device),
                    ring_attn_group=self.strategy.ring_attn_group,
                    pad_sequence=True,
                    packed_seq_lens=packed_seq_lens,
                )
            
            # Inject reward noise if configured
            if hasattr(self.args, 'reward_noise_type') and self.args.reward_noise_type == 'outlier':
                # ✅ Best noise: Sparse One-Sided Heavy-Tail Spike (Cauchy) with clipping
                # Goal: destroy MEAN-based group normalization, keep robust mean stable.
                # 策略：稀疏单边重尾尖峰噪声（Cauchy分布），破坏mean，保持median稳定
                p_group = getattr(self.args, 'reward_noise_group_prob', 0.2)        # p: 组污染概率
                gamma = getattr(self.args, 'reward_noise_cauchy_gamma', 1.0)        # γ: Cauchy尺度参数
                alpha = getattr(self.args, 'reward_noise_spike_scale', 10.0)        # α: spike缩放系数
                delta_max = getattr(self.args, 'reward_noise_spike_clip', 10.0)     # Δ_max: spike截断值
                n_samples_per_prompt = getattr(self.args, 'n_samples_per_prompt', 8)
                target_mode = getattr(self.args, 'reward_noise_target', 'argmax')   # 'argmax', 'argmin', or 'random'
                samples_per_group = getattr(self.args, 'reward_noise_samples_per_group', 1)  # 每组污染样本数
                
                # 记录原始统计量
                original_reward_min = reward.min().item()
                original_reward_max = reward.max().item()
                original_reward_mean = reward.mean().item()
                original_reward_std = reward.std().item()
                original_reward_median = reward.median().item()
                
                n_samples = reward.numel()
                n_groups = n_samples // n_samples_per_prompt
                
                # 边界检查
                if n_groups == 0 or n_samples % n_samples_per_prompt != 0:
                    if not hasattr(self, '_noise_warning_shown'):
                        self._noise_warning_shown = True
                        self.strategy.print(f"[Reward Noise] ⚠️ Warning: n_samples={n_samples} not divisible by n_samples_per_prompt={n_samples_per_prompt}")
                        self.strategy.print(f"[Reward Noise] ⚠️ Skipping noise injection (fallback)")
                    return reward.to("cpu")
                
                # 确保 samples_per_group 不超过组内样本数
                samples_per_group = min(samples_per_group, n_samples_per_prompt)
                
                original_shape = reward.shape
                reward_grouped = reward.view(n_groups, n_samples_per_prompt)
                
                # 记录组内原始统计量（用于对比）
                original_group_means = reward_grouped.mean(dim=-1)
                original_group_medians = reward_grouped.median(dim=-1).values
                
                # 🔥 采样 |Cauchy(0, γ)| 并截断 - 为每组每个被污染样本生成独立的 delta
                # Cauchy sampling via inverse CDF: x = gamma * tan(pi*(u-0.5))
                u = torch.rand((n_groups, samples_per_group), device=reward.device, dtype=reward.dtype)
                cauchy = gamma * torch.tan(torch.pi * (u - 0.5))
                delta = cauchy.abs().clamp(max=delta_max)  # Δ = min(|Cauchy(0,γ)|, Δ_max)
                
                # 🎲 以概率 p 对每组进行污染
                trigger = (torch.rand((n_groups,), device=reward.device) < p_group)
                total_poisoned = 0
                
                for g in range(n_groups):
                    if not trigger[g]:
                        continue
                    
                    # 选择被污染样本的索引（可能多个）
                    if target_mode == 'random':
                        # 随机选择 samples_per_group 个不重复的索引
                        indices = torch.randperm(n_samples_per_prompt, device=reward.device)[:samples_per_group].tolist()
                    elif target_mode == 'argmin':
                        # 选择 reward 最小的 samples_per_group 个样本
                        _, sorted_indices = torch.sort(reward_grouped[g])
                        indices = sorted_indices[:samples_per_group].tolist()
                    else:
                        # 默认 argmax：选择 reward 最大的 samples_per_group 个样本
                        _, sorted_indices = torch.sort(reward_grouped[g], descending=True)
                        indices = sorted_indices[:samples_per_group].tolist()
                    
                    # 对每个选中的样本加噪声
                    for k, idx in enumerate(indices):
                        # 单边正向spike: r'_j = r_j + α * Δ
                        reward_grouped[g, idx] = reward_grouped[g, idx] + alpha * delta[g, k]
                        total_poisoned += 1
                
                # 恢复原始shape
                reward = reward_grouped.view(original_shape)
                
                # 计算组内污染后的统计量
                reward_grouped_after = reward.view(n_groups, n_samples_per_prompt)
                poisoned_group_means = reward_grouped_after.mean(dim=-1)
                poisoned_group_medians = reward_grouped_after.median(dim=-1).values
                
                # Log noise injection info (initialization)
                if not hasattr(self, '_noise_log_counter'):
                    self._noise_log_counter = 0
                    self.strategy.print("=" * 80)
                    self.strategy.print(f"[Reward Noise] 🎯 Sparse One-Sided Heavy-Tail Spike (Cauchy) Strategy")
                    self.strategy.print(f"[Reward Noise] 📊 Config: p_group={p_group}, γ={gamma}, α={alpha}, Δ_max={delta_max}")
                    self.strategy.print(f"[Reward Noise] 📊 Target mode: {target_mode} (argmax=最大者, argmin=最小者, random=随机)")
                    self.strategy.print(f"[Reward Noise] 📊 Group size: {n_samples_per_prompt}, Samples poisoned per group: {samples_per_group}")
                    self.strategy.print(f"[Reward Noise] 🎯 Goal: Destroy MEAN-based normalization, keep MEDIAN stable")
                    self.strategy.print("=" * 80)
                
                # 🔥 详细的对比日志（每50次记录一次）
                if self._noise_log_counter % 50 == 0:
                    poisoned_mean = reward.mean().item()
                    poisoned_median = reward.median().item()
                    poisoned_std = reward.std().item()
                    poisoned_min = reward.min().item()
                    poisoned_max = reward.max().item()
                    
                    # 全局偏移量
                    mean_shift = abs(poisoned_mean - original_reward_mean)
                    median_shift = abs(poisoned_median - original_reward_median)
                    mean_shift_pct = mean_shift / (abs(original_reward_mean) + 1e-8) * 100
                    median_shift_pct = median_shift / (abs(original_reward_median) + 1e-8) * 100
                    std_explosion = poisoned_std / (original_reward_std + 1e-8)
                    
                    # 🔥 组内统计量（这才是GRPO归一化真正使用的）
                    group_mean_shifts = (poisoned_group_means - original_group_means).abs()
                    group_median_shifts = (poisoned_group_medians - original_group_medians).abs()
                    avg_group_mean_shift = group_mean_shifts.mean().item()
                    avg_group_median_shift = group_median_shifts.mean().item()
                    
                    # 统计实际污染组数
                    n_triggered = trigger.sum().item()
                    
                    self.strategy.print("-" * 80)
                    self.strategy.print(f"[Reward Noise] 📊 Cauchy Spike Injection Report (Call #{self._noise_log_counter})")
                    self.strategy.print(f"[Reward Noise] 🎲 Poisoned: {total_poisoned}/{n_groups} groups ({total_poisoned/n_groups*100:.1f}%), target: {target_mode}")
                    self.strategy.print(f"[Reward Noise] 🎲 Δ stats: mean={delta[trigger].mean().item() if n_triggered > 0 else 0:.3f}, max={delta[trigger].max().item() if n_triggered > 0 else 0:.3f}")
                    self.strategy.print(f"[Reward Noise] ")
                    self.strategy.print(f"[Reward Noise] 📈 GLOBAL Statistics:")
                    self.strategy.print(f"[Reward Noise]    Mean:   {original_reward_mean:+.4f} → {poisoned_mean:+.4f} (shift: {mean_shift_pct:+.1f}%)")
                    self.strategy.print(f"[Reward Noise]    Median: {original_reward_median:+.4f} → {poisoned_median:+.4f} (shift: {median_shift_pct:+.1f}%)")
                    self.strategy.print(f"[Reward Noise]    STD:    {original_reward_std:.4f} → {poisoned_std:.4f} (×{std_explosion:.2f})")
                    self.strategy.print(f"[Reward Noise] ")
                    self.strategy.print(f"[Reward Noise] 🎯 GROUP-WISE Statistics (Key for GRPO normalization):")
                    self.strategy.print(f"[Reward Noise]    Avg group MEAN shift:   {avg_group_mean_shift:.4f}  {'✅ GOOD!' if avg_group_mean_shift > 1 else '⚠️  Too Small!'}")
                    self.strategy.print(f"[Reward Noise]    Avg group MEDIAN shift: {avg_group_median_shift:.4f}  {'✅ GOOD!' if avg_group_median_shift < 1 else '⚠️  Too Large!'}")
                    self.strategy.print(f"[Reward Noise]    Ratio (mean/median):    {avg_group_mean_shift/(avg_group_median_shift+1e-8):.2f}x  {'✅ GOOD!' if avg_group_mean_shift/(avg_group_median_shift+1e-8) > 2 else '⚠️  Should be >2x'}")
                    self.strategy.print(f"[Reward Noise] ")
                    self.strategy.print(f"[Reward Noise] 📊 Range: [{poisoned_min:+.2f}, {poisoned_max:+.2f}]")
                    self.strategy.print("-" * 80)
                
                self._noise_log_counter += 1

            return reward.to("cpu")


class ILRRayActorGroup:
    """
    A group of ray actors
    Functions start with 'async' should return list of object refs

    Args:
        num_nodes (int): Number of nodes for this actor group.
        num_gpus_per_node (int): Number of gpus for this actor group.
        ray_actor_type (Type[BasePPORole]): PPO model type that this actor group serve on.
        pg (PlacementGroup, optional): Placement group to schedule actor on.
            If none, create new placement group automatically. Defaults to None.
        num_gpus_per_actor (float, optional): Number of gpus allocated for each actor.
            If < 1.0, multiple models can share same gpu. Defaults to 1.
    """

    def __init__(
        self,
        num_nodes,
        num_gpus_per_node,
        ray_actor_type: Type[ILR_BasePPORole],
        pg: PlacementGroup = None,
        num_gpus_per_actor=1,
        duplicate_actors: int = 1,
        resources: Dict[str, float] = None,
        num_resources_per_node: int = None,
    ) -> None:
        self._num_nodes = num_nodes
        self._num_gpus_per_node = num_gpus_per_node
        self.ray_actor_type = ray_actor_type
        # duplicate actors is ring_attn_size * tensor_parallel_size
        self.duplicate_actors = duplicate_actors

        # custom resources, see https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
        self._resources = resources
        self._num_resources_per_node = num_resources_per_node

        self._initiate_actors(pg, num_gpus_per_actor)

    def _initiate_actors(self, pg, num_gpus_per_actor):
        world_size = self._num_nodes * self._num_gpus_per_node

        # Use placement group to lock resources for models of same type
        if self._num_gpus_per_node > 1 and pg is None:
            bundles = [{"GPU": 1, "CPU": 1} for _ in range(self._num_nodes * self._num_gpus_per_node)]
            if self._resources:
                resources_name = list(self._resources.keys())[0]
                for i in range(len(bundles)):
                    bundles[i][resources_name] = self._num_resources_per_node

            pg = placement_group(bundles, strategy="PACK")
            ray.get(pg.ready())
        if pg:
            master_actor = self.ray_actor_type.options(
                num_cpus=num_gpus_per_actor,
                num_gpus=num_gpus_per_actor,
                resources=self._resources,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=0
                ),
            ).remote(world_size, 0, None, None)
        else:
            master_actor = self.ray_actor_type.options(
                num_cpus=num_gpus_per_actor,
                num_gpus=num_gpus_per_actor,
                resources=self._resources,
            ).remote(world_size, 0, None, None)
        self._actor_handlers = [master_actor]

        # Create worker actors
        if world_size > 1:
            master_addr, master_port = ray.get(master_actor.get_master_addr_port.remote())
            for rank in range(1, world_size):
                if pg:
                    worker_actor = self.ray_actor_type.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        resources=self._resources,
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=pg,
                            placement_group_bundle_index=rank,
                        ),
                    ).remote(world_size, rank, master_addr, master_port)
                else:
                    worker_actor = self.ray_actor_type.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        resources=self._resources,
                    ).remote(world_size, rank, master_addr, master_port)
                self._actor_handlers.append(worker_actor)

    def async_init_model_from_pretrained(
        self,
        *args,
        **kwargs,
    ):
        """Init model from pretrained checkpoint.

        Returns:
            List: list of remote object refs.
        """
        return [actor.init_model_from_pretrained.remote(*args, **kwargs) for actor in self._actor_handlers]

    def async_save_model(self):
        """Save actor model on rank 0.

        Returns:
            List: list of remote object refs.
        """
        return [actor.save_model.remote() for actor in self._actor_handlers]

    def async_run_method(self, method_name, *args, **kwargs):
        refs = []
        for actor in self._actor_handlers:
            method = getattr(actor, method_name)
            refs.append(method.remote(*args, **kwargs))
        return refs

    def async_run_method_batch(self, method_name, **kwargs):
        """Run method on all actors with batched input data asynchronously using round-robin scheduling.
        Each actor processes one chunk of data at a time. Actors in the same ring / tensor parallel group process the same chunk.

        Args:
            method_name (str): Name of the method to run
            **kwargs: Keyword arguments for the method. Each value should be a list/tensor of the same length.

        Returns:
            List[ray.ObjectRef]: List of remote object references to the results
        """
        # Check if all kwargs parameters are iterable
        for key, value in kwargs.items():
            if not hasattr(value, "__len__"):
                raise ValueError(f"Parameter {key} must be iterable")

        # Get the length of the first parameter as reference
        first_param = next(iter(kwargs.values()))
        total_length = len(first_param)

        # Verify all parameters have the same length
        for key, value in kwargs.items():
            if key != 'llm_mark':
                if len(value) != total_length:
                    raise ValueError(
                        f"All parameters must have the same length. {key} has length {len(value)}, expected {total_length}"
                    )

        # Calculate chunk size based on number of effective actors (considering ring groups)
        num_actors = len(self._actor_handlers)
        effective_actors = num_actors // self.duplicate_actors
        chunk_size = total_length // effective_actors
        assert (
            total_length >= effective_actors
        ), f"Total length {total_length} must be greater than or equal to effective actors {effective_actors}"
        if total_length % effective_actors != 0:
            chunk_size += 1

        all_data_ref = ray.put(kwargs)

        refs = []
        for chunk_idx in range(effective_actors):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, total_length)

            for j in range(self.duplicate_actors):
                actor_idx = chunk_idx * self.duplicate_actors + j
                actor = self._actor_handlers[actor_idx]

                refs.append(actor.execute_batch.remote(method_name, all_data_ref, start_idx, end_idx))

        return refs
