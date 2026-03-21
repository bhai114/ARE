
set -x

LLM1LR=1e-6
LLM1KL=0
LLM2LR=1e-6
LLM2KL=5e-7
TEMP=0.5
# Sparse One-Sided Heavy-Tail Spike (Cauchy) 噪声策略
NOISE_TYPE="outlier"           # 噪声类型：outlier
GROUP_PROB=0.2                 # p: 组污染概率（建议 0.1-0.3）
CAUCHY_GAMMA=1.0               # γ: Cauchy 尺度参数
SPIKE_SCALE=10.0               # α: spike 缩放系数
SPIKE_CLIP=10.0                # Δ_max: spike 截断值
NOISE_TARGET="argmax"          # 目标模式：argmax（组内最大者）或 random（随机）
TAG="_noise_${NOISE_TYPE}_cauchy_p${GROUP_PROB}_g${CAUCHY_GAMMA}_a${SPIKE_SCALE}_clip${SPIKE_CLIP}_${NOISE_TARGET}"


ray stop
ray start --head --node-ip-address 127.0.0.1 --temp-dir /gz-data/ARE_v1_noise/ray_tmp --num-gpus 8

# 等待 Ray Dashboard 启动
echo "等待 Ray Dashboard 启动..."
max_retries=30
retry_count=0
while ! curl -s http://127.0.0.1:8265 > /dev/null; do
    retry_count=$((retry_count + 1))
    if [ $retry_count -ge $max_retries ]; then
        echo "错误: Ray Dashboard 启动超时"
        ray stop
        exit 1
    fi
    echo "等待中... ($retry_count/$max_retries)"
    sleep 2
done
echo "Ray Dashboard 已就绪！"

# 直接运行（推荐用于单节点）
# 添加了离群点噪声参数来启用奖励噪声
cd /gz-data/ARE_v1_noise
python3 -m openrlhf.cli.train_ilr_ray \
   --ref_num_nodes 1 \
   --ref_num_gpus_per_node 8 \
   --reward_num_nodes 1 \
   --reward_num_gpus_per_node 8 \
   --actor_num_nodes 1 \
   --actor_num_gpus_per_node 8 \
   --vllm_num_engines 4 \
   --vllm_tensor_parallel_size 2 \
   --vllm_gpu_memory_utilization 0.2 \
   --colocate_actor_ref \
   --colocate_all_models \
   --vllm_enable_sleep \
   --deepspeed_enable_sleep \
   --micro_train_batch_size 1 \
   --train_batch_size 32 \
   --micro_rollout_batch_size 1 \
   --rollout_batch_size 32 \
   --n_samples_per_prompt 4 \
   --num_episodes 10 \
   --max_epochs 1 \
   --prompt_max_len 6144 \
   --max_samples 7500 \
   --generate_max_len 1536 \
   --gamma 1.0 \
   --top_p 0.95 \
   --use_kl_loss \
   --kl_estimator k2 \
   --advantage_estimator ilr \
   --zero_stage 3 \
   --bf16 \
   --input_key problem \
   --apply_chat_template \
   --normalize_reward \
   --adam_offload \
   --gradient_checkpointing \
   --load_checkpoint \
   --save_hf_ckpt \
   --save_steps 2 \
   --temperature ${TEMP} \
   --pretrain_llm1 /gz-data/models/Meta-Llama-3.1-8B-Instruct \
   --save_path_llm1 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/qwen2.5-1.5b-instruct-agt1 \
   --ckpt_path_llm1 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/qwen2.5-1.5b-instruct-agt1 \
   --use_tensorboard_llm1 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/tensorboard/qwen2.5-1.5b-instruct-agt1 \
   --init_kl_coef_llm1 ${LLM1KL} \
   --actor_learning_rate_llm1 ${LLM1LR} \
   --pretrain_llm2 /gz-data/models/Qwen2.5-7B-Instruct \
   --save_path_llm2 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/qwen2.5-1.5b-instruct-agt2 \
   --ckpt_path_llm2 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/qwen2.5-1.5b-instruct-agt2 \
   --use_tensorboard_llm2 /gz-data/ARE_v1_noise/group1_checkpoint/temperature${TEMP}_llm1lr${LLM1LR}_llm1kl${LLM1KL}_llm2lr${LLM2LR}_llm2kl${LLM2KL}${TAG}/tensorboard/qwen2.5-1.5b-instruct-agt2 \
   --init_kl_coef_llm2 ${LLM2KL} \
   --actor_learning_rate_llm2 ${LLM2LR} \
   --reward_pretrain /gz-data/models/AceMath-7B-RM \
   --reward_noise_type ${NOISE_TYPE} \
   --reward_noise_group_prob ${GROUP_PROB} \
   --reward_noise_cauchy_gamma ${CAUCHY_GAMMA} \
   --reward_noise_spike_scale ${SPIKE_SCALE} \
   --reward_noise_spike_clip ${SPIKE_CLIP} \
   --reward_noise_target ${NOISE_TARGET} \
   --eval_ability_file /gz-data/ARE_v1_noise/data/MATH/Valid.jsonl \
   --prompt_data /gz-data/ARE_v1_noise/data/MATH/Train.jsonl

ray stop
