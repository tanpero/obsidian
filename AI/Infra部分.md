下面继续以「零基础也能跟得上」的节奏，逐题铺前置知识，再回答问题。整体逻辑依然是：**先告诉你"这是什么"，再解释"为什么这样设计"以及"这里面的陷阱"**。

---

## Infra 第1题：不考虑 CPU offload，GRPO 训练时显存里有几个模型，考虑了能省多少显存？

### 前置知识：显存里的"房客"都有谁

大模型训练时，GPU 显存不是只放"一个模型"那么简单。一个模型在显存中至少拆成几部分：

- **模型参数（Parameters）**：权重矩阵，如 7B 模型用 BF16 存，约 14GB。
- **梯度（Gradients）**：反向传播时每个参数的梯度，大小与参数相同（14GB）。
- **优化器状态（Optimizer States）**：Adam 需要存一阶矩（momentum）和二阶矩（variance），各占一份参数大小，共 28GB（BF16）或 56GB（FP32）。
- **激活值（Activations）**：前向传播中间结果，用于反向计算梯度。大小与序列长度、batch size、模型层数成正比，是显存的大头之一。

这只是训练一个模型的开销。GRPO 是 RL 训练，情况更复杂。

### GRPO 的显存"房客"清单

GRPO 训练一个 step 的完整流程是：用当前策略（policy）生成一组回答 → 算奖励 → 算 advantage → 算 policy loss 和 KL loss → 反向传播更新 policy。这个流程里，显存里常驻或临时驻留的模型有：

**1. 策略模型（Policy Model，πθ）**

这是唯一参与梯度更新的模型。显存占用包括：
- 参数（BF16/FP16）
- 梯度
- 优化器状态（Adam）
- 激活值（rollout 和训练 forward 都会产生）

**2. 参考模型（Reference Model，πref）**

GRPO 需要计算 KL 散度，即当前策略与 SFT 参考模型的偏离程度。参考模型**不参与梯度更新**，只在前向传播时提供 log prob。

显存占用：
- 参数（BF16/FP16）
- **不需要梯度、不需要优化器状态**
- 激活值（只在计算 KL 时前向传播一次，可以即时释放）

**3. 奖励模型（Reward Model，RM）**

如果 reward 来自神经网络（如 RLHF 的 Reward Model），需要加载它给生成的回答打分。

显存占用：
- 参数
- 不需要梯度、不需要优化器状态（推理模式）
- 激活值

注意：如果 reward 来自**规则验证**（如代码单元测试、数学答案精确匹配），则不需要神经网络 RM，显存里省掉这一份。

**4. 推理引擎持有的模型副本（vLLM / SGLang）**

GRPO 的 rollout（生成回答）通常不直接用 PyTorch 的 `model.generate()`，而是用专门的推理引擎（vLLM 或 SGLang）来加速。这些引擎为了高效调度，会在显存里**额外维护一份模型权重**（或至少维护 KV cache 管理结构）。

严格来说，如果推理引擎和训练进程共享同一块 GPU，显存里会有：
- 推理引擎持有的模型权重（可以与训练权重共享，但通常实现上是独立的或至少部分独立的内存布局）
- **KV Cache**：这是推理时的显存巨兽。GRPO 的 group size 为 $G$，每条序列长度为 $L$，模型层数为 $L_{\text{layer}}$，注意力头数为 $H$，头维度为 $d_h$，则 KV Cache 总大小约为：
  $$2 \times G \times L_{\text{layer}} \times H \times d_h \times L \times \text{bytes\_per\_element}$$
  其中乘 2 是因为 K 和 V 各一份。以 BF16（2 字节）为例，一个 32B 模型、group size=16、长度=2048、32 层的配置，KV Cache 轻松占几十 GB。

### 不考虑 CPU offload 时的模型数量

总结：显存里**至少**有：

- **Policy 模型**（1 份，含参数+梯度+优化器状态+激活）
- **Reference 模型**（1 份参数）
- **Reward 模型**（0 或 1 份参数，取决于 reward 类型）
- **推理引擎的模型权重/KV Cache 管理**（至少 1 份参数 + 大量 KV Cache）

所以答案是：**显存里同时存在 2~4 份模型参数级别的数据，外加巨大的 KV Cache 和激活值**。具体：
- 纯规则 reward：Policy + Reference + 推理副本 ≈ **3 份参数 + KV Cache**
- 神经网络 reward：Policy + Reference + RM + 推理副本 ≈ **4 份参数 + KV Cache**

### CPU offload 能省多少？

**CPU offload** 指把不常访问的数据放到 CPU 内存（甚至 NVMe SSD），需要时再搬回 GPU。

在 GRPO 中，最常被 offload 的是：

**1. Reference 模型 offload**

参考模型只在计算 KL 时需要前向传播。可以：
- 把参考模型参数放 CPU 内存。
- 每次需要算 KL 时，把当前 batch 对应的层权重搬到 GPU，算完即扔。
- 或者更粗暴：整个参考模型放 CPU，需要时一次性搬过来做 forward，再搬回去。

节省：1 份模型参数。以 32B 模型 BF16 为例，约 **64GB**。

代价：CPU-GPU 搬运带宽成为瓶颈。PCIe 4.0 x16 约 32GB/s，搬 64GB 需要 2 秒，如果每 step 都搬，训练速度暴跌。通常需要**流水线重叠**——在 GPU 做 policy forward 时，异步预取 reference 模型的层。

**2. Reward 模型 offload**

如果 RM 很大（如 72B），几乎必须 offload。节省 1 份大参数。

**3. 优化器状态 offload（ZeRO-Offload）**

把 Adam 的一阶矩、二阶矩放 CPU，只在更新时搬回 GPU。节省 2~4 份参数大小的显存。

代价：CPU 计算和搬运开销。对于 GRPO，policy 的优化器状态是显存大头之一，offload 后通常能省 **2~3 倍模型参数**的显存。

**4. KV Cache offload？**

理论上可以把已完成的序列的 KV Cache 放 CPU，但 GRPO 的 rollout 和训练是紧密耦合的（需要算 advantage、需要 policy 和 reference 的 log prob），KV Cache 在训练阶段其实不需要保留（GRPO 不需要像自回归生成那样复用 KV Cache 做训练 forward），所以更常见的做法是**rollout 完立即释放 KV Cache**，而不是 offload。

### 实际能省多少的估算

假设一个 32B 模型，BF16：

| 组件 | 显存占用（估算） | Offload 后 |
|------|------------------|------------|
| Policy 参数 | 64 GB | 64 GB（必须留） |
| Policy 梯度 | 64 GB | 64 GB（必须留） |
| Adam 状态（FP32） | 128 GB | ~0（放 CPU） |
| Reference 参数 | 64 GB | ~0（放 CPU） |
| RM 参数（假设 7B） | 14 GB | ~0（放 CPU） |
| 激活值 | 可变，~50-100 GB | 部分可 offload |
| KV Cache（rollout） | ~30-60 GB | rollout 完即释放 |

不考虑 offload：峰值可能 **400GB+**，需要 8×A100（80GB）才能跑。
考虑 offload：峰值降到 **200GB 左右**，4×A100 即可。

所以 CPU offload 在 GRPO 中不是"锦上添花"，而是**工程必需**——没有它，中等规模模型都无法在消费级硬件上跑 RL。

---

## Infra 第2题：分布式推理：KV cache 传输优化、多卡通信优化策略

### 前置知识：为什么推理也要分布式

训练分布式是为了加速。推理分布式通常是为了**装下更大的模型**（单卡显存放不下）或**服务更高的并发**（多卡并行处理多个请求）。

大模型推理有两种基本并行策略：

- **张量并行（Tensor Parallelism, TP）**：把单层网络的权重矩阵切分到多张卡。例如线性层的权重矩阵按列切成 4 份，4 张卡各算一份，最后 all-gather 结果。适合单节点内多 GPU（NVLink 带宽高）。
- **流水线并行（Pipeline Parallelism, PP）**：把模型按层切成多段，每段放一张卡。卡 1 算完前 10 层传给卡 2 算后 10 层。适合跨节点（网络带宽低，但层间通信量小）。

KV Cache 的麻烦在于：它是**逐层产生、逐层消费**的。在 Transformer 中，第 $l$ 层计算出的 K、V 要缓存下来，供后续 token 在第 $l$ 层继续参与注意力计算。如果模型被 TP 或 PP 切分，KV Cache 也必须跟着切分或传输。

### KV Cache 传输优化

#### 1. TP 下的 KV Cache 切分

张量并行通常按**注意力头（head）**切分。比如 32 个头分到 4 张卡，每张卡管 8 个头。那么每张卡只需要存自己这 8 个头的 K 和 V。

**传输优化**：KV Cache 不需要跨卡传输——它天然跟着 head 走，本地存本地用。只有注意力计算的输出（经过 O 投影后）需要 all-reduce 聚合。

这是 TP 的优势：KV Cache 本地化管理，无跨卡传输开销。

#### 2. PP 下的 KV Cache 传输

流水线并行中，卡 1 算完第 1~10 层，把 hidden states 传给卡 2。但 KV Cache 不能跟着 hidden states 走——卡 1 产生的 K、V 需要在卡 1 上一直保留，直到整个序列生成结束。

**问题**：如果请求很长（如 8K），卡 1 上的 KV Cache 堆积如山，而卡 2 可能空闲等数据。

**优化策略**：
- **Micro-batch 流水线**：把一个大 batch 拆成多个 micro-batch，卡 1 处理 micro-batch 1 时，卡 2 处理 micro-batch 0，提高流水线填充率。但这不直接解决 KV Cache 传输问题。
- **KV Cache 跨节点压缩传输**：某些实现（如 DeepSpeed-Inference）在 PP 边界把 KV Cache 量化到 INT8 再传输，减少带宽占用。代价是精度损失。
- **ZeRO-Inference**：把不活跃的层的 KV Cache offload 到 CPU 或远程节点，需要时再取回。适合超长上下文。

#### 3. 跨请求 KV Cache 复用（Prefix Caching）

如果多个请求共享相同的前缀（如系统提示词、多轮对话的历史），它们的 KV Cache 是完全一样的。

**优化**：第一次计算完前缀的 KV Cache 后，把它存到一个**全局缓存池**。后续请求直接复用，跳过前缀部分的前向传播。

vLLM 的 **Prefix Caching** 和 SGLang 的 **RadixAttention** 都是这个思路。这本质上不是"传输优化"，而是**避免传输和计算**。

#### 4. 分页式 KV Cache（PagedAttention）

传统实现中，每个请求的 KV Cache 按最大可能长度预分配一块连续显存。如果实际生成长度差异大，显存浪费严重（一个请求只生成了 100 token，却占了 2048 的坑）。

**PagedAttention**（vLLM 提出）把 KV Cache 切成固定大小的**块（block，如每块 16 token）**，像操作系统虚拟内存一样按需分配、非连续存储。

**传输优化意义**：块化管理后，KV Cache 的搬运粒度从"整个序列"变成"一个块"，在多卡间传输或 CPU offload 时更灵活。同时显存碎片减少，能塞下更多并发请求的 KV Cache。

### 多卡通信优化策略

#### 1. 通信与计算重叠（Overlap）

在 TP 中，all-reduce 是躲不开的。优化思路是**把通信藏在计算后面**：

- 在 attention 计算的 Q×K 和 softmax 阶段，提前发起下一层的 all-reduce。
- 使用 **NCCL** 的异步操作和 **CUDA stream** 并行，让通信和计算在不同 stream 上跑。

#### 2. Ring Attention / Striped Attention

超长上下文（如 100K+）时，即使 TP 把 head 分了，单卡的 KV Cache 仍然太大。Ring Attention 把序列维度也切分：每张卡只处理序列的一个片段，注意力计算通过**环状通信**传递局部 softmax 统计量（max 和 sum）。

**通信量**：不是传整个 KV Cache，而是传 $O(\text{head} \times d_h)$ 的统计量，带宽需求大幅降低。

#### 3. 量化通信（Communication Quantization）

TP 的 all-reduce 通常传 FP16/BF16 的激活值。如果压缩到 FP8 甚至 INT8 再传，带宽减半。

**注意**：量化通信在训练 all-reduce 中风险大（梯度精度敏感），但在推理的激活值传输中相对安全，因为推理是前向传播，误差不会累积。

#### 4. 拓扑感知调度

多机多卡时，GPU 之间的物理连接拓扑不同（同节点 NVLink，跨节点 InfiniBand/RoCE）。调度器应该把需要频繁通信的 TP 组放在**同节点**（NVLink 带宽 900GB/s），把 PP 组放在**跨节点**（通信量小，对带宽不敏感）。

如果调度错误（比如 TP 组跨节点），KV Cache 相关的 all-gather/all-reduce 会卡在 25GB/s 的网络带宽上，推理延迟暴涨。

---

## Infra 第3题：INT8 与 FP8 优劣对比，训练分别用什么精度？

### 前置知识：为什么需要低精度

模型越来越大，显存和算力成为瓶颈。降低数值精度可以直接带来：
- **显存减半**：FP16（2 字节）→ FP8（1 字节），模型参数、激活值、KV Cache 都省一半。
- **算力提升**：NVIDIA Hopper（H100）的 Tensor Core 对 FP8 的峰值算力是 FP16 的 **2 倍**（如 H100 SXM 的 FP16 稠密算力 989 TFLOPS，FP8 是 1979 TFLOPS）。

但低精度的代价是**数值范围（动态范围）**和**精度（有效位数）**的压缩。

### INT8：整数的世界

INT8 用 8 位二进制表示整数，范围是 $[-128, 127]$（有符号）或 $[0, 255]$（无符号）。

**如何表示浮点数权重？**

通过**量化（Quantization）**：找一个缩放因子（scale）和零点（zero point），把浮点权重映射到整数：
$$w_{\text{int8}} = \text{round}\left( \frac{w_{\text{fp32}}}{\text{scale}} \right) + \text{zero\_point}$$

推理时反量化回来算。

**优点**：
- 硬件支持极广，从老显卡到手机 NPU 都支持 INT8。
- 整数运算比浮点更快、更省电。
- 对于权重分布均匀的情况，量化误差小。

**缺点**：
- **动态范围固定**：最大只能表示 255 个离散值。如果权重分布有极端异常值（outlier），大部分数值会被压缩到很小的区间，精度崩塌。
- **需要校准（Calibration）**：必须拿真实数据跑一遍，统计每层权重的 min/max，才能确定 scale。对新数据分布敏感。
- **训练困难**：INT8 的反向传播几乎不可行——梯度需要更细的粒度，整数无法表示小数梯度。

### FP8：浮点的妥协

FP8 是 NVIDIA 在 Hopper 架构推出的 8 位浮点格式，有两种变体：
- **E4M3**：4 位指数，3 位尾数，1 位符号。动态范围较小（~±448），但精度较高（3 位尾数）。
- **E5M2**：5 位指数，2 位尾数，1 位符号。动态范围较大（~±57344），但精度较低（2 位尾数）。

**优点**：
- **动态范围大**：E5M2 能表示的范围接近 FP16，对异常值容忍度高。
- **无需零点偏移**：浮点格式天然支持小数，量化/反量化更简单。
- **训练友好**：FP8 可以参与前向和反向传播（配合 FP16/BF16 主权重和梯度缩放）。

**缺点**：
- **硬件门槛高**：需要 Hopper（H100）或更新的架构，Ampere（A100）不支持。
- **精度仍有限**：E4M3 只有 3 位尾数，某些对精度敏感的层（如 softmax、layer norm）用 FP8 会掉点。
- **生态较新**：框架支持（PyTorch、Transformer Engine）不如 INT8 成熟。

### 训练分别用什么精度？

这是面试常考的工程细节，需要分层次回答：

**权重（Weight）存储**：
- 预训练/SFT 主权重：**BF16 或 FP16**。这是标准，FP8 目前极少直接存主权重。
- 推理加载时：可量化到 **INT8 或 FP8**。

**前向传播（Forward）**：
- 标准训练：**BF16**（推荐，比 FP16 更稳定，因为指数位更多，不易下溢）。
- FP8 训练（Transformer Engine）：**前向用 FP8**（E4M3 存激活，E5M2 存梯度），但内部维护一份 **FP16/BF16 主权重**，每次迭代把主权重 cast 到 FP8 做矩阵乘。

**反向传播（Backward）**：
- 激活梯度：**BF16/FP16**。FP8 的 E5M2 可以尝试存激活梯度，但通常需要**梯度缩放（Gradient Scaling）**防止下溢。
- 权重梯度：累加到 **FP32** 或 **BF16** 的主权重副本上。FP8 直接累加梯度会爆炸或消失。

**KV Cache**：
- 推理时：可用 **INT8 量化**（如 vLLM 的 KV Cache 量化）或 **FP8**（H100 原生支持），省一半显存。
- 训练时（如 RL rollout）：通常保持 **BF16/FP16**，因为训练需要频繁读写，量化反量化开销大。

**通信（All-Reduce / All-Gather）**：
- 训练时的梯度通信：**BF16/FP16**。INT8/FP8 量化通信在训练中有风险，除非用专门的压缩算法（如 1-bit Adam）。
- 推理时的激活通信：可尝试 **FP8** 压缩传输。

### 一句话总结

INT8 是"老牌经济适用房"，哪里都能跑，但动态范围窄、训练基本不可用；FP8 是"高端精装公寓"，Hopper 专属、动态范围好、能参与训练，但硬件门槛高、精度敏感层需回退。训练主流程目前仍以 **BF16 为主**，FP8 作为**矩阵乘加速的局部优化**（通过 Transformer Engine）逐渐普及。

---

## Infra 第4题：RL rollout 中的长尾问题是什么，有哪些解决方案？

### 前置知识：Rollout 的"众生相"

在 RL 训练中，rollout 指让当前策略生成回答的过程。一个 batch 里有多个 prompt，每个 prompt 生成一组回答（group）。这些回答的长度、生成时间、计算量差异巨大：

- 简单数学题：模型 50 个 token 就给出正确答案。
- 复杂代码题：模型思考 2000 个 token，中间多次自我纠正。
- 开放写作题：模型滔滔不绝，触碰到长度限制才停。

这就是**长尾（Long Tail）**：少数样本消耗了绝大部分计算资源。

### 长尾问题的具体表现

#### 1. 显存长尾

KV Cache 占用与序列长度成正比。一个 4000 token 的长序列的 KV Cache 是 100 token 短序列的 **40 倍**。如果 batch 里混了这两种序列，短序列的 KV Cache 早早算完，但显存不能释放——必须等整个 batch 最长的那个完成，才能一起进入训练阶段。

结果：显存被少数长序列占满，batch size 被迫缩小，GPU 利用率暴跌。

#### 2. 时间长尾（Latency Tail）

在 continuous batching 的推理引擎中，一个 batch 里 90% 的请求已经生成了结束符（EOS），但剩下 10% 还在疯狂输出。系统必须等这 10% 完成，才能把整个 batch 的结果返回给训练流程。

结果：GPU 空转（已经完成的序列占着 slot 不释放），吞吐量被长尾请求拖垮。

#### 3. 梯度长尾（Gradient Imbalance）

长序列的 loss 累加项更多，如果不做长度归一化，长序列的梯度天然更大，主导参数更新方向。模型被少数长样本带偏，短样本的学习信号被淹没。

### 解决方案

#### 1. 长度截断与课程学习（Length Truncation / Curriculum）

**硬截断**：设定最大生成长度（max length），超过直接截断。简单粗暴，但可能把正确答案截掉，reward=0，浪费计算。

**软截断/课程**：初期设短长度（如 512），模型学会基本套路后逐步放宽。这从**源头**减少长尾——模型初期不会生成超长废话。

**动态长度惩罚**：在 reward 里加入长度惩罚项（如 $-\alpha \cdot \text{length}$），鼓励模型简洁回答。GRPO 的 reward 设计中加入效率项，模型会主动控制长度。

#### 2. 分组调度（Bucketing / Grouping）

不按原始 batch 混合长短序列，而是**按长度分组**：
- 短序列组（0-512 token）一起 rollout。
- 中序列组（512-2048）一起 rollout。
- 长序列组（2048+）单独处理。

每组内长度差异小，padding 浪费少，KV Cache 分配更均匀。代价是全局 batch size 可能波动，需要动态调整 group size。

#### 3. 早停与投机解码（Early Stopping / Speculative Decoding）

**早停**：如果模型已经生成了明显无意义的循环（如重复同一句话），或 reward 已确定为 0（如代码编译失败且无法修复），提前终止生成，释放 KV Cache。

**投机解码（Speculative Decoding）**：用小模型（draft model）快速生成候选 token，大模型并行验证。对于短序列为主的 batch，这能 2~3 倍加速；但对于本来就慢的长序列，收益有限。

#### 4. 异步 Rollout 与 Partial Rollout

不把整个 batch 的 rollout 当作原子操作。AReal/slime 等框架把长序列切成多段，每段生成完后：
- 已完成的短序列立即进入 advantage 计算和训练。
- 未完成的长序列继续下一段 rollout。

这打破了"等最长序列"的同步锁，短序列的 GPU 算力和显存被及时回收。

#### 5. 长度归一化（Length Normalization）

在算 advantage 和 loss 时，把累加值除以序列长度：
$$\text{normalized\_loss} = \frac{1}{T} \sum_{t=1}^{T} \text{loss}_t$$

这消除梯度长尾，让长短序列在参数更新中权重平等。GRPO 的组内归一化（减 mean 除 std）已经部分缓解了这个问题，但全局的 batch 级长度归一化仍是常用 trick。

#### 6. 负载均衡的采样策略

在构造 prompt batch 时，**主动控制长度分布**。例如：
- 从数据集中按长度分桶，每轮训练从各桶均匀采样。
- 对超长 prompt（已知会生成长回答）降低采样概率，或拆成子问题。

---

## Infra 第5题：continuous batching 在 RL 训练时会有什么问题，vLLM 和 SGLang 的区别？

### 前置知识：从 Static Batching 到 Continuous Batching

传统推理用 **Static Batching**：等一个 batch 的 $N$ 个请求都到齐，一起推给模型，一起等结果。如果 $N$ 个请求长度不同，短的必须等长的，GPU 大量时间浪费在 padding 和空等上。

**Continuous Batching（也叫 In-flight Batching）** 是推理引擎的革命性优化：模型每 forward 一步（生成一个 token），调度器就检查是否有请求完成（生成了 EOS）。完成的请求立刻被踢出 batch，空出的 slot 马上塞入新请求。GPU 永远满负荷运转，没有"等最后一个"的空转。

### Continuous Batching 在 RL 训练时的特殊问题

RL 训练不是纯推理服务，它的 rollout 和训练是**交替进行**的，这带来了纯推理场景没有的问题：

#### 1. KV Cache 生命周期与训练 Forward 的冲突

Continuous batching 的核心是**KV Cache 动态管理**——请求完成后释放 KV Cache，新请求进来分配新的。但在 RL 中：

- Rollout 阶段：policy 生成回答，需要 KV Cache。
- 训练阶段：需要拿生成的回答和 prompt，重新做**训练 forward**（算 policy loss、KL loss、advantage）。这个训练 forward 是**非自回归的**（或至少不需要像生成那样逐 token 复用 KV Cache），它用的是**激活值**而非 KV Cache。

问题：推理引擎（vLLM/SGLang）管理的 KV Cache 和训练框架（PyTorch/DeepSpeed）管理的激活值是**两套显存池**。如果它们共享 GPU，continuous batching 的频繁分配/释放会导致**显存碎片**，训练 forward 时可能找不到足够大的连续显存块。

#### 2. 引用模型（Reference Model）的同步噩梦

GRPO 需要同时算 $\pi_\theta$ 和 $\pi_{\text{ref}}$ 的 log prob。如果 policy 用 vLLM/SGLang 做 continuous batching 生成，reference model 通常用普通 PyTorch forward。

问题：continuous batching 的调度是**异步的**——请求完成时间不确定。训练流程需要等整个 group 的 $G$ 个回答都完成，才能算 advantage。如果调度器不断把新请求塞进来，group 的边界被打乱，训练逻辑无法确定"哪 $G$ 个回答属于同一个 prompt"。

#### 3. 长度分布的剧烈波动

RL 训练中，策略在不断变化。初期模型生成短回答，KV Cache 需求小；后期模型学会长 CoT，KV Cache 需求暴增。Continuous batching 的调度器按**当前**请求长度分配 block，但策略突变时，预分配的 block 池可能瞬间耗尽或大量闲置。

#### 4. 梯度回传与推理引擎的耦合

vLLM/SGLang 是为**纯推理**设计的，内部大量 CUDA kernel 是手写优化的，不支持梯度回传。RL 训练需要：
- 用推理引擎生成回答。
- 把回答 token 重新输入 policy 网络，算 loss，反向传播。

这意味着**同一份模型权重，既要支持推理引擎的高效生成，又要支持 PyTorch 的自动微分**。工程上通常做法是：
- 推理引擎和训练进程**分离**（不同 GPU 或不同进程），通过 IPC/网络传输生成的 token。
- 或者**共享权重但分离计算图**：推理引擎只做无梯度 forward，训练进程做有梯度 forward。

无论哪种，continuous batching 的"随时插入新请求"特性都会增加**进程间同步**的复杂度。

### vLLM 与 SGLang 的区别

两者都是大模型推理引擎，但设计哲学和架构差异显著：

#### vLLM（UC Berkeley）

**核心创新**：**PagedAttention**。

把 KV Cache 切成固定大小的 block（如 16 token），像操作系统分页一样管理。显存分配按需、非连续，通过 block table 映射逻辑位置到物理位置。

**特点**：
- **显存效率高**：几乎没有 KV Cache 的 padding 浪费，能支持更高并发。
- **生态成熟**：与 HuggingFace 集成好，社区最大，各种量化、投机解码、prefix caching 插件丰富。
- **调度器**：以请求为单位，支持 continuous batching，但调度逻辑相对"重"（需要维护复杂的 block table）。
- **多模态/多轮**：支持，但主要通过外部封装实现。

**在 RL 中的问题**：
- PagedAttention 的 block table 与 PyTorch 的 tensor 布局差异大，把 vLLM 的 KV Cache 导出给训练用很困难。
- vLLM 的 continuous batching 是**全局调度**，不适合 RL 中"一个 prompt 的 group 必须一起完成"的约束。

#### SGLang（同样来自 Berkeley，但更偏编程语言视角）

**核心创新**：**RadixAttention** 和 **结构化生成（Structured Generation）**。

RadixAttention 把 KV Cache 组织成**树形结构（Radix Tree）**，自动复用不同请求共享的前缀。例如，100 个请求都基于同一个系统提示词，SGLang 只算一次前缀 KV Cache，然后 100 个请求各自分叉。

**特点**：
- **前缀复用极致**：对于共享前缀的场景（如批量相同 prompt 的不同采样温度），KV Cache 计算几乎为零。
- **编程模型友好**：提供类似 Python 的 DSL，方便写多轮对话、分支采样、并行解码等复杂逻辑。
- **调度轻量**：更灵活的 batch 管理，适合**编程式**的推理控制。
- **与训练框架的边界**：设计上更强调"推理即程序"，对 RL 训练的原生支持仍在发展中。

**在 RL 中的优势**：
- GRPO 的 group sampling（同一 prompt 生成 $G$ 个回答）天然共享前缀，RadixAttention 能极大节省这部分 KV Cache 和计算。
- 结构化生成可以强制输出格式（如 JSON、特定标签），在 RL 的 reward 解析中很有用。

#### 关键对比

| 维度 | vLLM | SGLang |
|------|------|--------|
| **核心抽象** | PagedAttention（分页内存） | RadixAttention（树形前缀复用） |
| **KV Cache 管理** | Block table，物理块映射 | Radix Tree，逻辑前缀共享 |
| **前缀复用** | Prefix Caching（手动/启发式） | 原生自动复用（Radix Tree） |
| **Continuous Batching** | 成熟，全局调度 | 支持，但更灵活 |
| **RL 适配性** | 生态大，但耦合重 | 前缀共享对 group sampling 友好 |
| **多模态** | 社区支持好 | 原生支持较好 |
| **易用性** | 开箱即用 | 需要一定学习成本（DSL） |

### 在 RL 训练中的选择

- 如果** group size 大、prompt 重复率高**（如 GRPO 的同一 prompt 采 $G$ 条）：SGLang 的 RadixAttention 能省大量前缀计算。
- 如果**生态稳定性优先、需要各种量化/压缩插件**：vLLM 更稳妥。
- 实际工程中，很多团队会**自研轻量推理后端**（基于 Transformers 的 `generate` 加简单 continuous batching），而非直接套用 vLLM/SGLang，因为 RL 的"生成-训练"耦合逻辑与纯推理服务的假设差异太大。

---

以上 5 题讲完。核心线索是：从 GRPO 显存里拥挤的"房客"们，到分布式推理中 KV Cache 的切分与传输，到低精度格式的工程权衡，到 RL rollout 中长短序列的零和博弈，再到 continuous batching 在"生成-训练"耦合场景下的水土不服——这些题目串起来，本质上是在问：**当模型规模膨胀后，显存和通信成为比算力更硬的瓶颈，工程优化如何从"让代码跑起来"升级为"让硬件满负荷运转"**。

下面继续以「零基础也能跟得上」的节奏，逐题铺前置知识，再回答问题。整体逻辑依然是：**先告诉你"这是什么"，再解释"为什么这样设计"以及"这里面的陷阱"**。

---

## Infra 第6题：vLLM / SGLang 怎么看利用率，KV cache 在训练里的利用率怎么看？

### 前置知识：GPU 利用率≠算力利用率

很多初学者看到 `nvidia-smi` 里 GPU-Util 100% 就以为训练/推理跑满了。实际上，GPU 利用率（GPU Utilization）通常指的是**时间维度上 GPU 引擎至少有一个处于活跃状态的占比**，它完全不能反映**实际算力是否被充分利用**。

真正的利用率要分两个层面：
1. **计算利用率（Arithmetic Intensity / FLOPs Utilization）**：Tensor Core 实际算出的 FLOPs 占理论峰值的百分比。A100 的 FP16 峰值 312 TFLOPS，如果你只跑到 50 TFLOPS，利用率只有 16%，即使 `nvidia-smi` 显示 100%。
2. **显存带宽利用率（Memory Bandwidth Utilization）**：数据搬运速度占显存带宽峰值的百分比。Transformer 通常是 memory-bound，瓶颈在搬数据，而不是算力。

### vLLM / SGLang 的利用率看什么

#### 1. 推理引擎的核心指标

推理服务不是训练，它的"利用率"要看**吞吐（Throughput）**和**延迟（Latency）**的帕累托前沿，而不是单卡 FLOPs。

**vLLM 的关键指标**：
- **Prefill throughput**（首 token 生成速度，tokens/s）：处理 prompt 的阶段，计算密集，看 Tensor Core 利用率。
- **Decode throughput**（后续 token 生成速度）：自回归阶段，每次只生成一个 token，但要把整个 KV Cache 从显存搬进来做 attention，是**显存带宽 bound**。
- **GPU KV Cache 利用率**：PagedAttention 的 block 分配率。如果 block table 里大量 block 只填了 1~2 个 token（因为请求长度差异大），显存利用率低。
- **Batch size 动态范围**：continuous batching 下，batch 中活跃请求数。如果因为长尾（第 4 题讲过）导致 batch 从 64 掉到 5，利用率暴跌。

**怎么看**：
- vLLM 自带 `--enable-chunked-prefill` 和 profiling 日志，可以输出每步的 batch size、KV cache 分配块数、调度等待队列长度。
- 如果**等待队列持续堆积**而 GPU batch size 上不去，说明调度或显存是瓶颈。
- 如果**batch size 很大但 decode throughput 很低**（远低于理论值），说明显存带宽被 KV Cache 拖垮，或者 attention 的 memory access pattern 不好。

#### 2. SGLang 的关键指标

SGLang 的 RadixAttention 把前缀复用做到极致，所以额外要看：
- **Radix Tree 命中率**：新请求的前缀在树中已存在的比例。命中率高意味着大量 KV Cache 复用，Prefill 阶段计算量锐减。
- **Fork/Join 开销**：SGLang 支持并行采样（如一个 prompt 同时生成 8 个回答），这会产生 Radix Tree 的分支。分支管理的 overhead 是否拖慢调度。

**怎么看**：
- SGLang 的 `metrics` 接口会暴露 cache hit rate、tree node 数量、调度延迟。
- 如果**cache hit rate 高但 throughput 没提升**，说明虽然省了计算，但树管理的 CPU overhead 或通信延迟吃掉了收益。

### KV Cache 在训练里的利用率怎么看

这是最容易混淆的点。很多人以为训练和推理一样需要"KV Cache 利用率"，但训练时的 KV Cache 逻辑完全不同。

#### 训练（尤其是 RL 训练）中的 KV Cache 本质

在**自回归生成（rollout）**阶段，KV Cache 是必需的：模型生成第 $t$ 个 token 时，需要前面 $1\sim t-1$ 的 K、V。这是**推理模式**。

但在**训练 forward（算 loss、反向传播）**阶段，通常**不需要 KV Cache**！训练时的 forward 是**并行的**：给定完整的序列 $(x, y)$，一次 forward 算出所有位置的 logits。Attention 计算用**全序列矩阵乘法**（$QK^T$），不需要逐 token 缓存。PyTorch 的 `nn.MultiheadAttention` 在训练时默认用 `is_causal=True` 的 mask，一次性算完。

**例外情况**：如果训练采用**序列并行（Sequence Parallelism）**或某些内存优化技术（如 FlashAttention 的某些变体），可能会把 KV 也做切分，但这不叫"KV Cache"，而是**激活值（activations）**的一部分。

#### 所以"KV Cache 在训练里的利用率"到底指什么？

在 RL 训练语境下，这个问题通常指两个层面：

**1. Rollout 阶段的 KV Cache 利用率**

GRPO/RL 的 rollout 用推理引擎（vLLM/SGLang）生成回答。这时的 KV Cache 利用率就是前面讲的推理利用率：
- **Block 分配率**：PagedAttention / RadixAttention 的显存块是否被充分填满。
- **Prefix 复用率**：同一 prompt 的 group sampling 是否共享了前缀 KV Cache。

**2. 训练 Forward 阶段的"类 KV"激活值利用率**

虽然不叫 KV Cache，但训练时 attention 的 $K, V$ 矩阵作为激活值被保存下来用于反向传播。在**梯度检查点（Gradient Checkpointing）**策略下：
- 如果不 checkpoint：每层 attention 的 $Q, K, V$ 都存下来，显存占用大，但反向传播快（直接读取）。
- 如果 checkpoint：只存输入，反向传播时重新计算 $K, V$，省显存但费算力。

这里的"利用率"其实是**显存-算力 tradeoff 的选择是否匹配当前硬件**。如果显存满而算力空，应该少 checkpoint；如果算力满而显存空，应该多 checkpoint。

#### 实际工程中的看板

在 RL 训练脚本（如 TRL、veRL、slime）中，通常监控：
- `max_memory_allocated` / `max_memory_reserved`：PyTorch 显存峰值。
- `kv_cache_block_usage`：推理引擎返回的 block 使用率。
- `rollout_time` vs `train_time`：如果 rollout 占 80% 时间，说明生成是瓶颈，KV Cache 管理或推理引擎是优化重点。
- `seq_len_distribution`：生成的序列长度分布。如果均值 500 但 max 8000，说明长尾严重（第 4 题），KV Cache 被少数长序列垄断。

---

## Infra 第7题：多机多卡 RL 训练时如何实现反向传播？

### 前置知识：反向传播不是"自动的"，它是分布式通信

单卡训练时，反向传播是 PyTorch 自动完成的：loss.backward() → 计算梯度 → 存在每个参数的 `.grad` 属性里。但多机多卡时，事情复杂得多。

**数据并行（Data Parallel, DP）**的基本逻辑：
- 4 张卡各处理 1/4 batch，各自算出梯度。
- 但参数必须全局一致更新，所以需要把 4 份梯度**聚合**成 1 份全局梯度，再各自更新。

这个聚合就是 **All-Reduce** 通信操作。反向传播在分布式语境下，等于**计算梯度 + 跨卡通信**。

### 多机多卡 RL 的特殊性

RL 训练比监督学习多了两个麻烦：

1. **Rollout 和 Update 的模型角色不同**：Rollout 时 policy 在做自回归生成（推理模式），Update 时在做标准 forward + backward（训练模式）。有些框架把 rollout 和 update 放在同一批 GPU 上，有些分开。
2. **Group 采样导致 batch 构造复杂**：GRPO 对一个 prompt 采 $G$ 条回答，这 $G$ 条可能分散在不同卡上，算 advantage 时需要跨卡聚合奖励信息。
3. **Reference Model 和 Policy 的同步**：GRPO 的 KL loss 需要同时前向传播 policy 和 reference，它们可能分布在不同节点。

### 反向传播的实现方式

#### 1. 数据并行（DP / DDP）+ 反向传播

最基础的方式。每张卡有完整的模型副本：
- **Forward**：各卡处理不同 micro-batch 的样本。
- **Backward**：各卡算出本地梯度。
- **All-Reduce**：用 `torch.distributed.all_reduce` 把梯度求平均。
- **Optimizer Step**：各卡用平均后的梯度独立更新本地参数（因为初始参数相同、梯度相同、优化器状态相同，更新后参数仍然一致）。

**在 RL 中**：
- Rollout 阶段：各卡独立生成 group 的一部分。如果 group size=16，4 卡，每卡生成 4 条。
- 奖励计算：可能涉及跨卡收集（如果用神经网络 RM，需要把生成的 token 序列传给 RM 所在节点）。
- Advantage 计算：GRPO 需要组内奖励的 mean 和 std，这要求**组内数据必须在同一卡或同一节点**，否则需要额外的 All-Gather 通信。
- Loss 计算 + Backward：标准 DP 流程。

**通信量**：与模型参数量成正比。32B 模型的梯度是 64GB（BF16），每 step 一次 All-Reduce，跨机时走 InfiniBand/RoCE，带宽是瓶颈。

#### 2. 张量并行（Tensor Parallel, TP）+ 反向传播

模型太大，单卡放不下，把单层切分到多张卡。例如 Attention 的 $W_Q, W_K, W_V, W_O$ 矩阵按列或行切开。

**Forward**：每张卡算自己那部分矩阵乘，中间结果通过 All-Gather / Reduce-Scatter 通信聚合。
**Backward**：梯度回传时，需要反向的通信。例如：
- 如果 forward 时做了 All-Gather，backward 时对应 Reduce-Scatter。
- 如果 forward 时做了 Reduce-Scatter，backward 时对应 All-Gather。

**在 RL 中**：
- TP 通常只用于**模型前向/反向**阶段，rollout 的生成也可以用 TP。
- TP 的通信发生在**节点内**（NVLink 带宽高），所以多机 RL 通常**机内 TP + 机间 DP**。
- 反向传播的通信是**每层的激活值梯度**，不是整个模型梯度，通信量小但频次高。

#### 3. 流水线并行（Pipeline Parallel, PP）+ 反向传播

模型按层切成多段，每段放一张卡。卡 1 算完第 1~N 层，把 hidden states 传给卡 2。

**Forward**：数据像流水线一样流动。
**Backward**：梯度从最后一层反向流回第一层。需要保存每层的激活值（或 checkpoint 重算）。

**在 RL 中**：
- PP 的麻烦是**bubble（气泡）**：卡 1 forward 完等卡 2，卡 2 backward 完等卡 1。如果 batch size 小，气泡占比大，利用率低。
- RL 的序列长度差异大（长尾问题），PP 的 micro-batch 调度更难平衡。

#### 4. 3D 并行（DP + TP + PP）的反向传播

大模型 RL（如 70B+）通常三种并行叠加：
- **TP**：机内，切分单层。
- **PP**：跨机，切分层。
- **DP**：最外层，不同数据副本。

**反向传播路径**：
1. 最外层 DP：各副本独立反向传播，最后 All-Reduce 梯度。
2. 中间层 PP：梯度沿流水线反向流动，跨机传激活值梯度。
3. 最内层 TP：每层内部 All-Reduce / Reduce-Scatter 梯度。

**通信复杂度极高**。工程上通常用 **DeepSpeed / Megatron-LM / FSDP** 封装这些通信。

#### 5. RL 特有的反向传播：Policy 和 Reference 的耦合

GRPO 的 loss 包含：
$$L = L_{\text{policy}} + \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

KL 项需要同时：
- Policy 的 forward：$\log \pi_\theta(y|x)$
- Reference 的 forward：$\log \pi_{\text{ref}}(y|x)$

**实现方式**：
- **同节点**：Policy 和 Reference 都加载到同一节点，各自做 forward，本地算 KL。反向传播只通过 policy。
- **异节点**：Reference 放在专门的推理节点，生成时把 token 序列传过去，异步算 log prob。KL 的梯度只和 policy 有关，reference 不参与 backward。

**关键陷阱**：如果 policy 和 reference 的并行策略（TP/PP/DP 分组）不一致，同一序列在两组 GPU 上的切分方式不同，log prob 的对应关系会乱，KL 计算错误。

### 一句话总结

多机多卡 RL 的反向传播 = **标准分布式 backward（TP/PP/DP 的通信组合）** + **RL 特有的跨模型梯度耦合（Policy 和 Reference 的 log prob 对齐）**。最稳妥的工程实践是：**机内 TP + 机间 DP，Policy 和 Reference 的并行拓扑完全一致，用 DeepSpeed ZeRO-3 或 Megatron 封装通信细节**。

---

## Infra 第8题：RL 训练有哪些异步框架，解决了同步训练的什么问题？

### 前置知识：同步训练的"空转诅咒"

标准 RL 训练（如 GRPO）是同步的：
1. **Rollout**：所有 worker 生成回答，等最慢的那个完成。
2. **Reward**：所有回答打完分，等最慢的那个完成。
3. **Advantage**：组内统计 mean/std，等组内全部完成。
4. **Backward**：算梯度，All-Reduce，更新参数。
5. 回到步骤 1。

每一步都是**全局同步点**。如果 32 张卡中 31 张的 rollout 只要 10 秒，1 张卡遇到超长序列要 60 秒，那 31 张卡空等 50 秒。这就是**同步诅咒**。

更深层的问题：
- **资源异构**：推理节点（做 rollout）和训练节点（做 backward）的 GPU 型号、数量可能不同，同步让它们互相拖累。
- **流水线断裂**：生成、打分、训练是三个阶段，同步模式下阶段间是串行的，没有重叠。
- **探索效率低**：模型每更新一次参数，才生成一批新数据。参数更新频率受限于最慢的环节。

### 异步框架的核心思想

异步 RL 的核心是**解耦（Decouple）**：把 Rollout、Reward、Training 变成独立的流水线环节，各自以最高效率运转，通过**队列（Queue）**或**回放缓冲区（Replay Buffer）**交换数据。

### 代表性异步框架

#### 1. 经典：A3C / IMPALA（Async RL 先驱）

虽然老，但思想不过时：
- **A3C（Asynchronous Advantage Actor-Critic）**：多个 worker 各自持有一份模型副本，独立与环境交互、算梯度，异步地更新到全局模型。不需要等任何人，谁算完谁更新。
- **IMPALA**：worker 只负责 rollout（生成轨迹），把轨迹扔进队列。Learner 从队列里取数据，批量训练。rollout 和 training 完全分离。

**解决的问题**：消除了 worker 间的同步等待，rollout 速度不再受最慢 worker 拖累。

**代价**：staleness（陈旧性）。worker 用的模型可能是 10 步前的旧版本，梯度方向可能过时。

#### 2. RLHF 时代的异步：Ray RLlib / Tune

基于 Ray 的分布式框架：
- **Rollout Worker**：一组 GPU/CPU 专门做环境交互（在 LLM 语境下就是生成回答）。
- **Trainer**：一组 GPU 专门做模型更新。
- **Replay Buffer**：中央或分布式的经验池，rollout worker 往里塞数据，trainer 往外取。

**解决的问题**：
- 资源弹性：可以动态增减 rollout worker。
- 任务异构：rollout 可以用轻量 GPU（如 T4），training 用重载 GPU（如 A100）。
- 连续生产：rollout 不停，training 也不停，数据在缓冲池里流动。

**在 LLM RL 中的问题**：传统 RLlib 为游戏/机器人设计，trajectory 是固定长度的状态-动作序列。LLM 的 trajectory 是变长 token 序列，且需要 KV Cache、continuous batching 等，RLlib 不直接适配。

#### 3. LLM 专用异步：veRL / slime / AReal

这些是针对 LLM RL 的近期框架：

**veRL（Vectorized RL）**：
- 把 rollout 和 training 分离到不同进程/节点。
- Rollout 节点用 vLLM/SGLang 做高效生成，生成完的 trajectory 序列化后通过 **ZeroMQ / gRPC** 传给 training 节点。
- Training 节点维护一个**环形缓冲区（Ring Buffer）**，攒够一个 batch 就训练，不等待特定 rollout 完成。

**解决的问题**：
- **推理引擎与训练框架解耦**：vLLM 的 CUDA stream 和 PyTorch 的 backward 不会互相干扰。
- **Continuous batching 的独立调度**：rollout 节点可以按自己的节奏做 continuous batching，不受 training 的同步点打断。
- **动态 batch size**：training 节点根据缓冲区里的数据量动态决定 batch size，而不是固定 group size。

**代价**：
- **staleness**：training 用的数据可能是几步前的旧 policy 生成的，importance sampling 的假设（数据来自当前 policy）被违反。需要小学习率或 trust region 约束来补偿。
- **通信开销**：trajectory（token IDs + log probs + rewards）数据量大，跨节点传输带宽可能成为新瓶颈。

**slime**：
- 强调**流式数据流（Streaming）**：rollout 生成一条回答，立刻送入 advantage 计算和梯度准备，不等整个 group 完成。
- **部分 rollout（Partial Rollout）**：长序列切成多段，每段完成就进入训练流水线。

**解决的问题**：
- **长尾延迟**：超长序列不再阻塞整个 batch。
- **显存周转**：短序列的 KV Cache 和激活值及时释放，不被长序列绑架。

**代价**：
- **信用分配复杂**：部分 rollout 的 advantage 需要 Critic 或自举估计，引入偏差。
- **流水线调试难**：数据在多个阶段流动，定位 NaN 或 loss 异常更困难。

#### 4. 异步的极致：分离式架构（Disaggregated Serving + Training）

把 rollout 和 training 放到完全独立的集群：
- **Rollout Cluster**：专门的推理集群，用 TP + continuous batching 服务化地生成回答。可以复用现有的推理服务（如 vLLM 集群）。
- **Training Cluster**：专门的训练集群，从对象存储（S3/MinIO）或消息队列（Kafka）读取 trajectory 数据。
- **Model Sync**：training 集群定期把新 checkpoint 推送到模型仓库，rollout 集群异步加载。

**解决的问题**：
- **极致资源解耦**：推理集群和训练集群可以独立扩缩容。
- **高可用**：推理集群不依赖训练集群的稳定性。

**代价**：
- **staleness 极大**：rollout 用的模型可能落后训练数小时，RL 的 on-policy 假设被严重违反，训练可能发散。通常需要配合**大 batch size、小学习率、强 KL 约束**来稳定。
- **工程复杂度**：两套集群的模型版本管理、数据一致性、故障恢复都是难题。

### 同步 vs 异步的权衡

| 维度 | 同步（如标准 GRPO） | 异步（如 veRL/slime） |
|------|---------------------|----------------------|
| **实现复杂度** | 低 | 高 |
| **资源利用率** | 受最慢节点拖累 | 高，各组件满负荷 |
| **样本新鲜度** | 100% on-policy | 有 staleness，偏 off-policy |
| **训练稳定性** | 高，梯度方向可靠 | 需小学习率/强约束补偿 |
| **扩展性** | 受同步点限制 | 易扩展到多机多集群 |
| **调试难度** | 低 | 高，数据流追踪困难 |

**工程建议**：模型 < 70B、节点 < 8 台时，同步更稳妥；模型 > 100B 或需要跨集群部署时，异步是必选项，但 staleness 监控（如记录 trajectory 的 policy 版本号、训练时的 KL 散度）必须到位。

---

## Infra 第9题：AReal 或者其他 partially rollout 框架，在 rollout 时，会不会保存之前 policy 的 KV cache？

### 前置知识：Partial Rollout 是什么

标准 rollout 是"一气呵成"：从 prompt 开始，模型一直生成到 EOS 或长度限制，中间不停。Partial Rollout 说：太长的序列等不起，我把它切成多段，每段（如 256 token）生成完后，先拿去算 advantage、更新模型，再继续下一段。

这要求模型能**断点续传**：第一段生成到 token 256 停下，保存当前状态；等训练更新完（或只是等调度），再从 token 256 继续生成 256 个。

### KV Cache 在断点续传中的角色

自回归生成的"状态"就是**KV Cache**。模型生成到第 $t$ 步时，前面 $1\sim t$ 的 K、V 已经计算好并缓存。如果要从第 $t+1$ 步继续，只需要：
1. 输入第 $t+1$ 步的新 token。
2. 查询之前缓存的 $K_{1\sim t}, V_{1\sim t}$ 做 attention。
3. 同时更新缓存，加入 $K_{t+1}, V_{t+1}$。

所以**保存 KV Cache = 保存生成状态**。没有 KV Cache，重新生成就要从头算，浪费巨大。

### 问题核心：保存"之前 policy"的 KV Cache 是否必要？

这取决于 partial rollout 的具体实现：

#### 情况 1：同步 Partial Rollout（同一次迭代内分段）

**流程**：
- Step 1：Policy 生成 segment 1（token 1~256），保存 KV Cache。
- Step 2：立即用 segment 1 的 reward 和后续 Critic 估计算 advantage，更新 policy。
- Step 3：用**更新后的 policy** 生成 segment 2（token 257~512）。

**是否保存之前 policy 的 KV Cache？**

**不需要，也不能用**。

因为 Step 3 用的是**新 policy**（参数已更新），而 KV Cache 是**旧 policy** 在 Step 1 时产生的。Attention 的 K、V 是由每一层的 $W_K, W_V$ 投影得到的，如果 $W_K, W_V$ 变了，旧的 K、V 与新参数不兼容。强行复用会导致 attention 输出混乱，逻辑错误。

**正确做法**：每段生成完，KV Cache 即丢弃。下一段用新模型重新从头计算，或者至少重新计算该段的 K、V（如果实现了某种增量更新，但参数变了就不存在增量）。

#### 情况 2：异步 Partial Rollout（跨迭代分段）

**流程**：
- Iteration 1：Policy v1 生成 segment 1（1~256），保存 KV Cache 和生成的 token 到缓冲区。
- Iteration 2：训练节点用 segment 1 的数据训练，更新到 Policy v2。
- Iteration 3：Policy v2 要生成 segment 2（257~512），但它需要 segment 1 的上下文。

**是否保存之前 policy 的 KV Cache？**

**保存 token 序列，但不保存 KV Cache**。

原因同上：Policy v2 的参数变了，v1 的 KV Cache 对 v2 无效。但 v2 可以从 token 序列（1~256）重新计算 KV Cache。这虽然费了重新计算的前向传播，但保证了正确性。

**工程优化**：如果 segment 1 的 token 序列很短，重新计算的代价小；如果很长，可以考虑**把 segment 1 的 token 作为 prefix，用 v2 重新跑一遍 prefill**，生成新的 KV Cache，再继续生成 segment 2。这就是标准的"prefix caching"思路。

#### 情况 3：AReal 的特殊设计（假设性分析，基于公开讨论）

AReal 的卖点是**实时性**和**低延迟**。它可能采用以下策略：

**策略 A：冻结 policy 的某些层，复用 KV Cache**

如果 partial rollout 的更新只涉及模型的部分层（如只更新 lm_head 或最后几层），前面层的参数没变，它们的 KV Cache 理论上可以复用。但这要求：
- 更新层和 KV Cache 层严格分离。
- 工程上实现层级的 KV Cache 隔离。

这在实践中极少见，因为 RL 的 backward 会更新所有层。

**策略 B：Reference Model 的 KV Cache 复用**

GRPO 需要 reference model 的 log prob。Reference 模型是**冻结的**，它的 KV Cache 一旦计算完就可以长期保存。

**AReal 可能的做法**：
- 在 segment 1 生成时，同时用 policy 和 reference 做 forward。
- 保存 reference 的 KV Cache（因为 reference 永不更新）。
- 下一段 segment 2 生成时，policy 重新计算 KV Cache，但 reference 的 KV Cache 从缓存加载，省一份 forward。

**节省**：reference 的 forward 计算量。如果 reference 和 policy 同规模，这能省约 30~40% 的 rollout 时间。

**策略 C：Critic 的 KV Cache 复用**

如果用了 Critic（非 GRPO 场景），Critic 也是阶段性更新或冻结的，它的 KV Cache 同样可以跨 segment 复用。

### 关键结论

| 模型 | 是否保存 KV Cache | 原因 |
|------|-------------------|------|
| **当前 Policy** | **不保存**（或保存即丢弃） | 参数每步更新，旧 KV Cache 失效 |
| **Reference Model** | **可以保存** | 参数冻结，KV Cache 长期有效 |
| **Critic** | **可以保存** | 更新频率低或冻结 |
| **旧 Policy（用于 importance sampling）** | **不保存** | 虽然参数固定，但通常 rollout 完即丢弃，不需要续传 |

**工程陷阱**：有些新手为了省显存，试图把 rollout 的 KV Cache 保留到训练阶段复用。但训练阶段的 forward 是**非自回归的**（全序列并行），且参数已更新，KV Cache 既不正确也不必要。正确的显存管理是：**rollout 完成 → 提取 token 序列和 log prob → 立即释放 KV Cache → 训练阶段重新 forward**。

---

## Infra 第10题：MoE 的 EP 对 throughput 的影响

### 前置知识：EP（Expert Parallelism）是什么

MoE（Mixture of Experts）把模型分成多个"专家"（Expert），每个 token 只激活少数专家（如 Top-2）。专家数量通常很多（如 64、128、256），远超 GPU 数量。

**Expert Parallelism（EP）** 解决"专家太多，GPU 太少"的问题：把专家分组，每组放到不同 GPU 上。例如 64 个专家，8 张 GPU，每张 GPU 放 8 个专家。

当 token 需要找专家 3 和专家 50 时：
- 专家 3 在 GPU 0 上，token 的数据要送到 GPU 0。
- 专家 50 在 GPU 7 上，token 的数据要送到 GPU 7。

这就是 **All-to-All 通信**：每张卡都要把本地 token 按照目标专家分组，发送到对应的卡，同时接收其他卡发来的、需要本地专家处理的 token。

### EP 对 Throughput 的影响

Throughput（吞吐量）通常指**单位时间处理的 token 数**（tokens/s）。EP 对它的影响是双刃剑：

#### 正面影响：稀疏激活带来的算力节省

- 如果模型总参数量 100B，但每个 token 只激活 10B，那么**每次 forward 的计算量只有 Dense 模型的 1/10**。
- 在理想情况下，throughput 应该是 Dense 的 **~10 倍**（忽略通信）。

#### 负面影响：All-to-All 通信 overhead

这是 EP 的命门：

**1. 通信量与 token 数、专家数成正比**

假设 batch size 为 $B$，序列长度为 $L$，每个 token 选 $K$ 个专家，隐藏维度为 $H$。

每个 token 需要发送给 $K$ 个专家，数据量是 $K \times H$（token 的 hidden state）。总发送量：
$$\text{Total Traffic} = B \times L \times K \times H \times N_{\text{EP}}$$

其中 $N_{\text{EP}}$ 是 EP 的并行度（GPU 数）。All-to-All 的复杂度是 $O(N_{\text{EP}})$，每对 GPU 之间都要交换数据。

**2. 延迟与带宽瓶颈**

- **机内（Intra-node）**：NVLink 带宽 900GB/s，All-to-All 很快，throughput 损失小。
- **机间（Inter-node）**：InfiniBand/RoCE 带宽 200~400Gbps（约 25~50GB/s），All-to-All 跨机通信成为瓶颈。

**实际影响**：
- 8 卡单机（NVLink）：EP 的通信 overhead 通常 < 5%，throughput 接近理论值。
- 64 卡跨 8 机（IB）：All-to-All 可能占 30~50% 时间，throughput 暴跌。

#### 3. 负载不均衡的放大效应

如果 Router 分配不均（第 11 题算法部分讲过），某些专家过载：
- 目标 GPU 接收的 token 数远超其他，计算时间变长。
- All-to-All 是同步操作，所有 GPU 要等最慢的那个完成。
- 一个专家过载 → 整张卡变慢 → 整个集群空等。

**对 throughput 的毁灭性影响**：负载不均衡时，EP 的实际 throughput 可能只有均衡时的 **1/3~1/2**。

#### 4. 显存碎片与分配延迟

PagedAttention / Expert Choice 等机制需要动态分配显存块给不同专家。如果 token 分布突发变化，显存分配延迟增加，GPU 计算单元空闲等待。

### 优化策略与 Throughput 的权衡

#### 1. EP 分组大小（EP Size）

不是所有专家都跨所有 GPU。可以**分层 EP**：
- 机内 EP（8 卡）：专家在机内分配，All-to-All 走 NVLink。
- 机间 DP（Data Parallel）：不同机处理不同 batch 数据。

**效果**：把跨机 All-to-All 变成机内高速通信 + 机间无通信（DP 不通信激活值），throughput 大幅提升。

#### 2. 通信与计算重叠（Overlap）

在专家计算的同时，预取下一批 token 的 All-to-All 数据。利用 **CUDA stream 并行**和 **NCCL 异步通信**：
- Stream 1：做当前专家的 FFN 计算。
- Stream 2：发起下一层的 All-to-All 通信。

**效果**：隐藏通信延迟，理想情况下 throughput 接近无通信的理论值。但 All-to-All 的同步特性使得重叠难度大，通常只能重叠一部分。

#### 3. 量化通信（FP8/INT8 All-to-All）

把 hidden state 从 BF16 量化到 FP8 再传输，通信量减半。

**效果**：throughput 提升 ~30~50%（因为通信是瓶颈）。
**代价**：精度损失，需要验证对模型效果的影响。

#### 4. 动态负载均衡（Dynamic Load Balancing）

根据实时负载调整专家分配：
- 如果专家 3 过载，把部分 token 路由到专家 4（次优但空闲）。
- 或者动态迁移专家权重到空闲 GPU。

**效果**：减少同步等待，throughput 更稳定。
**代价**：Router 决策更复杂，可能引入训练不稳定性。

#### 5. 专家聚合（Expert Aggregation）

如果专家数量远多于 GPU，可以把多个小专家**合并**成一个大专家，减少 EP 的并行度 $N_{\text{EP}}$，降低 All-to-All 的复杂度。

**效果**：通信次数减少，throughput 提升。
**代价**：损失了细粒度稀疏性，每个 token 激活的参数增加。

### 实际数据参考

以 DeepSeek-V2（236B 总参数，21B 激活）为例：
- 无 EP（Dense 21B）：throughput 基线。
- 机内 EP（8 GPU）：throughput 约为 Dense 的 **5~7 倍**（稀疏激活收益打折扣，因为 Router 和通信 overhead）。
- 跨机 EP（64 GPU）：如果 All-to-All 优化不好，throughput 可能只比 Dense 高 **2~3 倍**，甚至更低。

**核心结论**：EP 的 throughput 不是自动提升的，它取决于**All-to-All 的通信带宽、负载均衡度、重叠效率**。在机内 NVLink 场景下，EP 是 MoE 的加速器；在跨机网络场景下，EP 是 throughput 的绞索，优化不好反而比 Dense 更慢。

---

以上 5 题讲完。核心线索是：从推理引擎的利用率看板到 KV Cache 在训练/推理中的不同生命周期，到多机多卡反向传播的通信迷宫，到异步框架对同步诅咒的解放及其 staleness 代价，再到 partial rollout 中 KV Cache 复用的陷阱，最后到 MoE EP 的通信瓶颈——这些题目串起来，本质上是在问：**当单卡算力见顶后，分布式系统的通信效率、显存周转速度和流水线重叠度，决定了 RL 训练能否真正 scale**。

下面继续以「零基础也能跟得上」的节奏，逐题铺前置知识，再回答问题。整体逻辑依然是：**先告诉你"这是什么"，再解释"为什么这样设计"以及"这里面的陷阱"**。

---

## Infra 第11题：Long context 场景下的 compute-communication overlap，Megatron 和 FSDP 各自的 parallelism

### 前置知识：Long Context 为什么是一场"显存与通信"的灾难

标准 Transformer 的 Attention 计算复杂度是 $O(L^2)$——序列长度翻一倍，计算量翻四倍。更隐蔽的是**通信复杂度**：

- 在数据并行（DP）中，梯度 All-Reduce 的通信量与模型参数量成正比，看起来与序列长度无关。
- 但在**张量并行（TP）**和**序列并行（SP）**中，激活值（Activations）需要在卡间传输，而激活值的大小与序列长度 $L$ 成正比。

当 $L$ 从 2K 拉到 128K 甚至 1M：
- KV Cache 显存占用：$2 \times L \times H \times d_h \times \text{layers}$，线性爆炸。
- TP 的 All-Gather / Reduce-Scatter：每次传输的 hidden states 大小与 $L$ 成正比。
- PP 的跨阶段传输：每层的输出激活值也与 $L$ 成正比。

**Compute-Communication Overlap** 的核心思想：GPU 不能干等着数据传完。理想情况下，计算单元（Tensor Core）和通信单元（NIC / NVLink）同时工作，通信被"隐藏"在计算背后。

### Long Context 下的 Overlap 挑战

Long Context 让 Overlap 变难，因为**计算-通信比（Arithmetic Intensity）**变了：

- 短序列（$L=2K$）：Attention 计算快，通信占比低，Overlap 容易。
- 长序列（$L=128K$）：Attention 的 $O(L^2)$ 计算确实变大了，但 TP 通信量只增长 $O(L)$。看起来计算增长更快，应该更容易 Overlap？
- **陷阱**：实际中，长序列的 KV Cache 导致显存带宽瓶颈（memory-bound），Tensor Core 利用率下降；同时通信的**绝对时间**仍然很长，且通信启动开销（latency）不变，占比反而上升。

### Megatron-LM 的 Parallelism 策略

Megatron 是 NVIDIA 开源的分布式训练框架，定义了 LLM 训练的"黄金标准"并行组合：

#### 1. Tensor Parallelism（TP）+ Sequence Parallelism（SP）

**TP**：把单层内的矩阵按列/行切分到同节点 GPU（通常 8 卡）。例如 Attention 的 $W_Q, W_K, W_V$ 按头切分，每张卡算一部分头。

**SP**：在 TP 基础上，把**LayerNorm、Dropout 的输入激活值**也沿序列维度切分。没有 SP 时，这些操作虽然计算量小，但需要在 TP 组内 All-Gather 完整序列，浪费显存和通信。

**Long Context 下的 Overlap**：
- Megatron 的 TP 通信（All-Gather / Reduce-Scatter）发生在每层的前向和后向。
- **Overlap 策略**：把 TP 的通信和 CUDA kernel launch 重叠。例如，在 MLP 的第二层线性变换做矩阵乘时，后台启动下一层 Attention 的 QKV All-Gather。
- 长序列时，Megatron 的 **SP** 把 LayerNorm 的激活值通信从 $O(L \times H \times N_{\text{TP}})$ 降到 $O(L/ N_{\text{TP}} \times H)$，显著减少通信量。

#### 2. Pipeline Parallelism（PP）

按层切分模型。卡 1 算层 1~N，传给卡 2 算层 N+1~2N。

**Long Context 下的问题**：
- PP 的 bubble（空闲等待）与 micro-batch 数量相关。长序列时，micro-batch 的激活值太大，能塞进的 micro-batch 数减少，bubble 占比上升。
- **Overlap 策略**：Megatron 的 **Interleaved PP**（交错调度）把层交错排布，增加并发度，用计算掩盖通信。但长序列下激活值显存吃紧，interleaved 的显存开销可能无法接受。

#### 3. Context Parallelism（CP）—— Megatron 的长上下文新武器

这是针对 Long Context 的专门优化。把**输入序列本身**切分到不同节点，每张卡只处理一段序列。

配合 **Ring Attention**（或 Striped Attention）：
- 每张卡只存本地序列段的 Q。
- K、V 以"环状"在节点间传递：卡 1 把 K、V 传给卡 2，卡 2 算完本地 Q 与传入 K、V 的 attention 后，再传给卡 3，依此类推。
- 同时，卡 1 在等卡 2 传回结果时，可以计算本地 Q 与本地 K、V 的 attention。

**Compute-Communication Overlap 的极致体现**：计算当前 block 的 attention score 的同时，NCCL 在后台传输下一个 block 的 K、V。通信完全被计算掩盖。

**Megatron 的 CP 特点**：与 TP、PP 正交。TP 切分 hidden dim，CP 切分 seq dim。CP 的通信是 point-to-point（环状），不是 all-to-all，带宽需求更可控。

### FSDP（Fully Sharded Data Parallel）的 Parallelism 策略

FSDP（PyTorch 原生，即 ZeRO-3）的核心是**参数分片**：模型的每一层参数被切分到所有 DP 卡上，每张卡只存 $1/N$ 的参数。

**通信模式**：
- **Forward 前**：All-Gather 该层参数，把分片拼成完整参数。
- **Backward 后**：Reduce-Scatter 梯度，把梯度平均分回各卡。

**Long Context 下的 FSDP**：
- FSDP 的通信量只与**参数量**有关，与序列长度无关。看起来 Long Context 不影响 FSDP？
- **陷阱**：FSDP 的 All-Gather 和 Reduce-Scatter 发生在**每层**，而长序列时每层 forward/backward 时间变长（因为 activation 大、attention 计算慢）。这反而给了 FSDP 更多的 Overlap 机会——参数通信可以藏在漫长的 activation 计算背后。
- 但 FSDP 不处理序列切分。如果单卡显存放不下 $L=128K$ 的完整 activation，FSDP 本身无能为力，必须配合 TP/SP/CP。

**FSDP 的 Overlap 策略**：
- **Pre-fetch**：在当前层 forward 时，异步预取下一层的参数分片。
- **Backward 重叠**：梯度计算与梯度分片通信重叠。
- 长序列下，由于每层计算时间增加，pre-fetch 的窗口更大，FSDP 的通信更容易被完全隐藏。

### Megatron vs FSDP 在 Long Context 中的角色对比

| 维度 | Megatron (TP+PP+CP) | FSDP (DP) |
|------|---------------------|-----------|
| **切分对象** | 层内参数 / 序列 / 层间 | 整层参数 |
| **通信模式** | All-Gather/Reduce-Scatter (TP), P2P (CP), P2P (PP) | All-Gather/Reduce-Scatter |
| **与序列长度关系** | 激活值通信 $\propto L$ | 通信与 $L$ 无关 |
| **Long Context 杀手锏** | Context Parallelism + Ring Attention | 无序列切分能力 |
| **Overlap 重点** | 环状 P2P 通信与 Attention 计算重叠 | 参数通信与层计算重叠 |
| **适用场景** | 超大模型 + 超长序列（>32K） | 中小模型或短序列的显存优化 |

**工程现实**：Long Context 训练通常是 **Megatron 的 CP+TP+PP** 与 **FSDP 的 DP** 叠加。例如：
- 8 卡机内：TP（切 hidden dim）+ CP（切 seq dim）。
- 跨机：PP（切层）+ FSDP（参数分片的数据并行）。

**Overlap 的调度关键**：CP 的 Ring Attention 通信、TP 的 All-Gather、FSDP 的参数预取，三者的 NCCL stream 不能互相阻塞。Megatron 通过精细的 CUDA stream 优先级管理，让 CP 的 P2P 走独立 stream，与 TP 的 collective 通信并行。

---

## Infra 第12题：确定性模式怎么开，什么是 batch invariance，是什么导致的，有没有 atom add，atom add 能解决吗？

### 前置知识：浮点数不是数学

在纸面上，$(a + b) + c = a + (b + c)$ 天经地义。但在计算机里，浮点数的位数有限（FP16 10 位尾数，BF16 7 位，FP32 23 位），每次加法都要**舍入（round-off）**到最近的可表示数。

所以：
$$(a \oplus b) \oplus c \neq a \oplus (b \oplus c)$$

其中 $\oplus$ 是浮点加法。这个**非结合性**是分布式训练非确定性的根源。

### 确定性模式（Deterministic Mode）怎么开

PyTorch 提供了系统级开关：

```python
torch.use_deterministic_algorithms(True)
# 或环境变量
CUBLAS_WORKSPACE_CONFIG=:4096:8
```

这强制：
1. **固定的 CUDA kernel 选择**：CUDNN 不再根据启发式选择不同算法，而是固定一种。
2. **固定的原子操作顺序**：某些 reduction 操作（如 `sum`）的线程调度固定。
3. **禁止异步行为**：CUDA launch 顺序严格同步。
4. **固定随机种子**：`torch.manual_seed`, `torch.cuda.manual_seed_all`。

**代价**：性能通常下降 10~30%。因为确定性模式放弃了某些非确定性但更快的算法（如某些 winograd 卷积、异步 reduction）。

### 什么是 Batch Invariance

Batch Invariance（批不变性）指：**同一个 batch 的数据，无论用单卡跑全量，还是用 $N$ 卡数据并行各跑 $1/N$，最终梯度/loss 应该完全一致。**

理想世界的数学：
$$\text{Global Gradient} = \frac{1}{N} \sum_{i=1}^{N} \text{Local Gradient}_i = \text{Single-Card Gradient on Full Batch}$$

现实世界的浮点：
- 单卡跑 batch size 64：梯度是 64 个样本梯度的**顺序累加**。
- 4 卡各跑 batch size 16：每张卡先累加 16 个，然后 4 个结果通过 All-Reduce（通常是 Ring-Reduce 或 Tree-Reduce）**再次累加**。

由于浮点加法的非结合性，"先加 16 个再跨卡加"与"一次加 64 个"的舍入路径不同，结果会有微小差异（通常在 $10^{-6} \sim 10^{-4}$ 量级）。

### 是什么导致的

#### 1. All-Reduce 的累加顺序

Ring All-Reduce 把梯度张量切成 $M$ 个 chunk，每张卡按环状顺序接收并累加邻居的 chunk。Tree All-Reduce 用二叉树结构。两种结构的**元素级累加顺序**完全不同。

例如，梯度值 $[0.1, 0.2, 0.3, ..., 0.000001]$：
- 单卡顺序累加：$(...((0.1 + 0.2) + 0.3) + ... + 0.000001)$
- 4 卡分片：卡 1 累加前 16 个得 $S_1$，卡 2 累加接下来 16 个得 $S_2$，然后 $S_1 + S_2$。

当 $S_1$ 已经很大（如 1000），而卡 2 的某个小值（如 0.0001）加入时，FP16 的精度可能直接把它吞掉（$1000 + 0.0001 \approx 1000$），但单卡累加时这个小值可能在早期就被加入，影响了中间结果。

#### 2. CUDA Kernel 的线程调度

GPU 是 SIMT 架构，一个 warp 内 32 个线程同时执行。在做 reduction（如 `torch.sum`）时，线程以树状或 shuffle 方式累加。每次运行的线程调度（warp 的 launch 顺序）可能不同，导致累加顺序不同。

#### 3. Atomic Add（原子加）

在 CUDA 中，当多个线程/块同时写一个内存地址时，需要用 `atomicAdd`。它保证**写入不冲突**（不会丢数据），但不保证**顺序**。

假设 3 个线程同时要执行 `atomicAdd(addr, val_i)`：
- 运行 A：线程 1 先写，线程 2 再写，线程 3 最后写。结果：$((0 + v_1) + v_2) + v_3$
- 运行 B：线程 2 先写，线程 3 再写，线程 1 最后写。结果：$((0 + v_2) + v_3) + v_1$

由于浮点加法的非结合性，运行 A 和运行 B 的最终结果可能不同。这就是**非确定性**。

#### 4. BatchNorm / LayerNorm 的统计量

分布式训练时，BatchNorm 需要跨卡同步均值和方差。如果卡数不同，统计量的累加顺序不同，导致 $\mu$ 和 $\sigma$ 有微小差异，进而影响归一化结果。LLM 中常用的 LayerNorm 虽不跨卡同步 batch 统计量（它在序列维度内计算），但某些实现（如 fused kernel）的内部累加顺序仍可能非确定。

### Atomic Add 能解决吗？

**不能根本解决。**

`atomicAdd` 解决的是**数据竞争（Race Condition）**——确保多个线程同时写同一个地址时，不会互相覆盖导致数据丢失。但它**不解决顺序问题**。

在浮点世界：
- `atomicAdd` 保证结果 = 所有输入的**某个排列**的累加。
- 但每次运行的排列可能不同。
- 只要排列不同，浮点累加结果就不同。

**唯一能让 atomic add 确定的方法**：强制所有线程**串行**写入（一个写完下一个写），但这会摧毁 GPU 并行度，性能暴跌，通常不可接受。

### 真正的解决方案

| 方案 | 原理 | 代价 |
|------|------|------|
| **FP32 累加（FP32 Master Weights）** | 用更高精度做梯度累加，减少舍入误差 | 显存和带宽增加 |
| **Kahan Summation** | 补偿算法，跟踪并补偿舍入误差 | 计算开销略增 |
| **固定顺序 Tree Reduce** | 不使用 Ring，而用确定性树结构，且每步累加顺序固定 | 通信延迟可能增加 |
| **接受微小差异** | 在 LLM 训练中，$10^{-6}$ 的 loss 差异通常不影响收敛 | 无法保证 bitwise reproducible |

**工程现实**：大多数 LLM 训练团队**不追求严格的 batch invariance**。因为：
1. 深度学习本身对微小噪声鲁棒（SGD 的随机性就是噪声）。
2. 追求确定性会损失 10~30% 性能，不划算。
3. 真正需要确定性的是**调试阶段**（定位 NaN 或 loss  spike 时），此时单独开确定性模式跑小 batch 复现。

---

## Infra 第13题：AReal 和 slime 对 RL rollout bottleneck 的理解有什么不同？

### 前置知识：Rollout Bottleneck 的两种面孔

在 LLM RL 中，rollout（生成回答）通常占整个训练时间的 **60~80%**。这个瓶颈有两种表现：
- **时间瓶颈**：生成是逐 token 的自回归，无法并行，一条长序列要几十秒。
- **资源瓶颈**：KV Cache 占用大，group size 大时显存爆炸，GPU 无法同时塞下很多并发请求。

不同框架对"哪个是主因"的判断不同，导致架构设计分道扬镳。

### AReal 的理解：Bottleneck 在于"同步等待完整序列"

AReal（Async Real-time / Actor with Real-time rollout）的核心观察是：

**Rollout 的延迟不是均匀分布的，而是极端长尾的。** 同一个 group 里的 16 条回答，15 条 5 秒完成，1 条 60 秒完成。传统同步训练必须等这 1 条，15 条占用的 KV Cache 和 GPU slot 被绑架 55 秒。

**AReal 的解决逻辑**：
- **Partial Rollout（分段生成）**：把长序列切成多段（如每 256 token 一段），生成完一段就送入训练流水线，不等整条序列结束。
- **异步释放**：短序列完成后立刻释放 KV Cache 和 GPU slot，长序列继续生成。
- **时间维度解耦**：Bottleneck 是"完整序列的端到端延迟"，通过切分把时间轴上的长尾截断。

**AReal 的架构特征**：
- Rollout 和 Training 是**弱耦合**的。Training 可以消费"半成品"轨迹（部分序列）。
- 需要 Critic 或自举（bootstrapping）来估计未完成段的剩余价值，这引入了偏差，但换来了吞吐。
- 对 KV Cache 的态度：**用完即弃**。不保留跨段的旧 policy KV Cache（因为 policy 参数在训练后已更新），每段重新计算。

### slime 的理解：Bottleneck 在于"数据在不同阶段间的搬运和格式转换"

slime（从命名看，强调"流式、无缝、黏合"）的核心观察是：

**Rollout 慢不是因为生成本身，而是因为生成后的数据在"推理引擎 → 奖励计算 → 训练框架"之间的流转太低效。** 数据被反复序列化、反序列化、CPU-GPU 拷贝、格式转换（vLLM 的 tensor → PyTorch tensor → Megatron tensor），这些 overhead 吞噬了有效计算时间。

**slime 的解决逻辑**：
- **统一数据流（Unified Data Flow）**：从生成到训练，数据以**零拷贝（Zero-Copy）**方式在 GPU 显存内流转，避免 CPU 中转。
- **空间/流水线维度解耦**：Bottleneck 是"阶段间的边界摩擦"，通过把 Rollout、Reward、Training 塞进同一个**数据流图**中，像管道一样连续处理。
- 对 Megatron 的深度集成：slime 不重新发明分布式并行，而是让数据流直接适配 Megatron 的 TP/PP/DP 通信原语，减少格式转换。

**slime 的架构特征**：
- 强调 **Streaming**：数据像 slime 一样流动，没有明显的"生成阶段结束"和"训练阶段开始"的边界。
- 可能采用 **Micro-batch 流水线**：Rollout 生成一个 micro-batch 的 token，立刻流入 Reward 计算，再流入 Training，三个 stage 在 GPU 上像工厂流水线一样重叠。
- 对 KV Cache 的态度：在 Rollout 阶段充分利用（如 Prefix Caching），但重点优化的是**数据离开 KV Cache 后的流转路径**。

### 核心不同

| 维度 | AReal | slime |
|------|-------|-------|
| **Bottleneck 归因** | 时间维度的长尾延迟（单条序列太长） | 空间/流水线的阶段间摩擦（数据搬运） |
| **切分维度** | 沿**序列长度**切分（Partial Rollout） | 沿**batch/流水线**切分（Streaming Micro-batch） |
| **优化目标** | 降低单次迭代的**延迟**（Latency） | 提升端到端的**吞吐**（Throughput） |
| **KV Cache 策略** | 分段释放，不跨段复用 | 流式周转，强调显存池复用 |
| **与训练耦合** | 弱耦合，训练可消费半成品 | 强耦合，数据流贯穿所有阶段 |
| **适用场景** | 超长序列（>8K）、实时性要求高 | 大规模集群、高并发、batch 巨大 |

**一句话总结**：AReal 认为 rollout 的敌人是**"长序列的同步锁"**，所以把时间切碎；slime 认为敌人是**"阶段间的数据搬运"**，所以把空间/流水线打通。两者可以互补：用 slime 的流式架构承载 AReal 的分段生成，实现既低延迟又高吞吐。

---

## Infra 第14题：full async staleness 怎么看，训练时大概是多少？

### 前置知识：Staleness 是异步训练的"陈年佳酿"

在同步训练中（标准 GRPO），Rollout 用的 Policy 和当前正在更新的 Policy 是**同一版本**（on-policy）。所有 GPU 在第 $t$ 步用 $\pi_{\theta_t}$ 生成数据，算梯度，更新到 $\theta_{t+1}$，然后所有人用 $\theta_{t+1}$ 再生成。

在异步训练中，Rollout Worker 和 Training Worker 解耦：
- Rollout Worker A 在第 $t$ 步用 $\pi_{\theta_t}$ 生成数据，传给队列。
- Training Worker 同时从队列里取数据，可能是第 $t-5$ 步、第 $t-10$ 步甚至更早的数据。
- 当 Training Worker 用这批数据算出梯度并更新参数时，Rollout Worker A 可能已经用 $\theta_{t+1}$ 在生成新数据了。

**Staleness（陈旧度）** = 用于计算梯度的数据，其生成时的模型版本与当前最新模型版本的差距。

### 怎么看 Staleness

#### 1. 步数差（Step Lag）

最直接：数据是第 $t-k$ 步的模型生成的，当前是第 $t$ 步，staleness = $k$。

**优点**：简单可监控。
**缺点**：不同数据在队列里停留时间不同，同一个 training batch 里可能混着 staleness=3 和 staleness=20 的数据，步数差不能反映分布。

#### 2. KL 散度（Policy Drift）

更本质的度量：staleness=5 的模型和 staleness=50 的模型，对同一条数据的 log prob 差异可能天壤之别。用 KL 散度衡量：
$$D_{\text{KL}}(\pi_{\theta_t} \| \pi_{\theta_{t-k}})$$

如果 $D_{\text{KL}} < 0.01$，说明模型变化不大，staleness 可接受；如果 $> 0.1$，说明策略已漂移很远，旧数据基本失效。

**工程监控**：在训练脚本里，对每条训练数据同时跑当前 policy 和生成时的 policy（或一个缓存的旧版本），实时统计 KL。

#### 3. 参数距离（Parameter Distance）

$$\|\theta_t - \theta_{t-k}\|_2$$

简单但粗糙。LLM 参数空间维度极高，微小参数变化可能导致输出分布剧变，也可能毫无影响。不如 KL 散度直接。

#### 4. 奖励/优势漂移（Reward Drift）

用当前 policy 重新评估旧数据的 reward / advantage，看与训练时使用的值差异多少。如果 advantage 符号都变了（原来认为是好的，现在看是坏的），staleness 已严重。

### 训练时 Staleness 大概是多少

这取决于**异步程度**和**系统吞吐**：

#### 轻度异步（Semi-Async / Near-Online）
- **Staleness**：1~3 个 training steps。
- **特征**：Rollout 和 Training 在同一集群，rollout 完一个 micro-batch 立刻送入训练，几乎无队列堆积。
- **影响**：几乎无感。KL 散度通常 $< 0.005$，学习率无需调整。
- **适用**：单机 8 卡或同节点，rollout 和 training 共享 GPU 时间片。

#### 中度异步（Decoupled Async）
- **Staleness**：5~15 个 training steps。
- **特征**：Rollout 集群和 Training 集群分离，通过队列/对象存储交换数据。队列深度中等。
- **影响**：需要**小学习率**（通常降为同步的 1/3~1/2），**强 KL 约束**（$\beta$ 增大），或**importance sampling 修正**（但修正方差大）。
- **KL 散度**：通常 0.01~0.05。
- **适用**：大多数工业级 LLM RL 系统，追求吞吐和硬件利用率。

#### 完全异步（Full Async / Extreme Async）
- **Staleness**：20~100+ 个 training steps，甚至按**小时**计。
- **特征**：Rollout 服务是独立部署的在线服务（如生产环境的推理集群），Training 是离线任务。Rollout 模型定期从 checkpoint 加载（如每 30 分钟），但训练持续进行。
- **影响**：严重 off-policy。必须配合：
  - **极小的学习率**。
  - **强 clip 或硬 KL 约束**。
  - **V-trace / IMPALA 的 importance sampling 截断**（限制 IS ratio 最大值）。
  - **或者干脆用离线 RL 算法**（如 AWAC、IQL），它们就是为高 staleness 设计的。
- **KL 散度**：可能 > 0.1，甚至 0.5+。
- **风险**：训练发散、模式崩溃、Reward Hacking 急剧恶化。

### 经验值参考

在公开的 LLM RL 工程实践中（如一些大厂分享）：

| 系统规模 | 典型 Staleness | 调控手段 |
|----------|----------------|----------|
| 实验室（8~16 卡） | 1~3 steps | 无需特殊处理 |
| 中小规模（32~128 卡） | 5~10 steps | 学习率 ×0.5，KL β ×1.5 |
| 大规模（256+ 卡，分离集群） | 10~30 steps | 需要 IS 修正、动态 KL、或定期冻结 rollout 模型 |
| 超大规模（推理集群 + 训练集群） | 50+ steps / 小时级 | 必须用离线 RL 或频繁同步（如每 100 steps 推一次模型） |

**关键认知**：Staleness 不是越小越好。staleness=0 就是同步，利用率低。工程上通常把 staleness 控制在**KL 散度 < 0.02** 的范围内，这个阈值对应的步数因模型大小和学习率而异，通常是 **5~20 steps**。

---

## Infra 第15题：slime 里 data 怎么流，Megatron 怎么结合，loss 怎么算？

### 前置知识：为什么数据流是 RL 系统的隐形杀手

标准 PyTorch 训练的数据流很简单：
```
DataLoader (CPU) → GPU Tensor → Model Forward → Loss → Backward → Optimizer
```

RL 训练的数据流是灾难：
```
Prompts (CPU) → GPU Rollout (生成 token) → CPU/GPU Reward Model (打分) 
→ CPU Buffer (排序/筛选) → GPU Training (算 loss) → Backward
```

每一步都涉及：
- **跨进程通信**：Rollout 进程（用 vLLM）和 Training 进程（用 PyTorch）是不同进程。
- **跨设备拷贝**：token IDs、log probs、rewards、attention masks 在 CPU 和 GPU 之间反复搬运。
- **格式转换**：vLLM 的采样结果格式 ≠ PyTorch Dataset 格式 ≠ Megatron 的 batch 格式。
- **分布式对齐**：Megatron 要求数据按 TP/PP/DP 的特定维度切分，而 Rollout 生成的数据是"自然"的序列。

slime 的核心使命就是**把这团乱麻捋成一条顺滑的 GPU 内数据流**。

### slime 里的数据流

slime 的设计哲学是**"数据一旦上 GPU，就不下 CPU"**。

#### 阶段 1：Prompt Injection（注入）

- Prompts 从数据加载器进入 GPU 显存，格式已经是 Megatron 期望的 **packed tensor**（padding 到统一长度或采用 varlen 格式）。
- 如果 slime 支持 **RadixAttention / Prefix Caching**，共享前缀的 prompt 只存一份 KV Cache，后续 prompt 通过指针引用。

#### 阶段 2：Rollout（生成）

- 数据直接进入 slime 集成的推理后端（可能是定制版 vLLM/SGLang，或 slime 自研的 lightweight generator）。
- 生成的 token、log probs、hidden states（可选）直接写入**预分配的显存池**，格式与下游训练兼容。
- **Zero-Copy**：生成的数据不经过 CPU 内存，不序列化/反序列化，直接通过显存指针传递。

#### 阶段 3：Reward & Reference（打分与参考）

- 如果 Reward Model 和 Reference Model 也在同一集群，它们的 forward 输入直接引用 Rollout 的显存输出。
- **流式处理**：一个 micro-batch 的序列生成到第 $t$ 个 token 时，如果不需要完整序列就能算部分 reward（如 per-token reward），可以**流水启动** Reward Model。
- 对于需要完整序列的 reward（如规则验证、单元测试），序列完成后通过 **GPU Direct RDMA / NVLink** 传给验证节点（如果验证在 CPU 上，则这是不可避免的出口）。

#### 阶段 4：Training Buffer（训练缓冲）

- 数据以 **Megatron Micro-Batch** 的格式排布在显存池中。
- 不是"等一个 group 全部完成再入队"，而是**流式入队**：一个 sequence 完成并打完分，立刻成为一个可用的 training sample。
- slime 可能维护一个 **Ring Buffer** 或 **Priority Queue**，按 staleness 或 reward 优先级供 training worker 消费。

#### 阶段 5：Training Forward & Backward

- Training Worker 从显存池直接读取数据，送入 Megatron 封装的 model forward。
- Backward 的梯度通过 Megatron 的通信原语（TP All-Reduce / PP P2P / DP Reduce-Scatter）流动。

### 与 Megatron 的结合

slime 不重新发明分布式并行，而是**寄生在 Megatron 的并行基础设施上**：

#### 1. 并行组初始化复用

Megatron 启动时会创建：
- **TP Group**：机内张量并行组。
- **PP Group**：跨机流水线组。
- **DP Group**：数据并行组。

slime 直接复用这些 NCCL communicator。Rollout 阶段如果需要 TP（如大模型 rollout 也用张量并行），slime 使用 Megatron 初始化的 TP Group 做 All-Gather / Reduce-Scatter。

#### 2. 数据格式对齐

Megatron 的 forward 期望输入是：
- `input_ids`: `[seq_len, batch_size]` 或 `[total_tokens]`（varlen）。
- `position_ids`: 对应位置编码。
- `attention_mask`: 因果掩码或 padding 掩码。

slime 的 Rollout 输出天然就是 token ID 序列。slime 负责：
- 把不同长度的序列 **pack** 成 Megatron 支持的 varlen batch（记录每个 sequence 的 offset 和 length）。
- 生成 **causal mask** 和 **position ids**。
- 如果是 **PP（Pipeline Parallel）**，slime 需要按 PP 的 stage 切分输入，把对应层的 hidden states 传给下游 stage。

#### 3. 模型权重共享

Megatron 的模型权重以 **Sharded Tensor** 形式存在（被 TP/PP/DP 切分）。slime 的 Rollout 和 Training 共享同一份 Megatron 模型实例：
- **Rollout 模式**：模型切到 eval 模式，使用 TP All-Gather 拼出完整层做生成。
- **Training 模式**：模型切到 train 模式，forward/backward 走 Megatron 的分布式路径。

**关键工程**：Rollout 和 Training 的切换必须**零拷贝**。slime 通过控制 Megatron 的 `torch.nn.Module` 的 `forward` 模式切换，而不是重新加载权重。

#### 4. Loss 计算的分布式适配

### Loss 怎么算

在 slime 的数据流中，Loss 计算发生在 Training Worker 上，但它必须适配 Megatron 的分布式环境。

#### 标准 GRPO Loss（回顾）

$$L = \frac{1}{G} \sum_{i=1}^{G} \left[ \min\left( r_i \hat{A}_i, r_i^{\text{clip}} \hat{A}_i \right) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

其中 $r_i = \frac{\pi_\theta(y_i)}{\pi_{\text{old}}(y_i)}$。

#### slime 中的分布式 Loss 计算

**1. 数据并行（DP）维度**

不同 DP 组处理不同的 prompt group。例如：
- DP Group 0：处理 Prompt A，生成 group size=8 条回答。
- DP Group 1：处理 Prompt B，生成 group size=8 条回答。

每个 DP 组**独立计算**自己 prompt 的 advantage（组内 mean/std）和 policy loss。Loss 是 local 的，不需要跨 DP 组通信。

**2. 张量并行（TP）维度**

同一条 sequence 的 forward 被 TP 组切分。例如：
- TP Rank 0：算前一半 attention heads 的 log probs。
- TP Rank 1：算后一半 attention heads 的 log probs。

log probs 需要**跨 TP 组 All-Gather**（或 Reduce-Scatter 后 Gather）才能拼出完整序列的 log prob。slime 复用 Megatron 的 TP 通信完成这个拼接。

**3. 流水线并行（PP）维度**

如果模型用了 PP，一条 sequence 的 forward 跨越多张卡。slime 的 Loss 计算通常发生在 **PP 的最后一个 stage**（因为 lm_head 和 loss 计算在最后一层）。

PP 的前几个 stage 只负责传 hidden states，不参与 loss 计算。slime 需要确保：
- 前向传播时，各 stage 的 hidden states 通过 Megatron 的 P2P 通信传递。
- 反向传播时，loss 梯度从最后一个 stage 反向流回第一个 stage。

**4. 参考模型（Reference）的 Loss 拼接**

GRPO 的 KL 项需要 $\log \pi_{\text{ref}}(y)$。如果 reference 也是 Megatron 分布式模型：
- slime 可能在 Rollout 阶段就同时跑 reference forward，把 reference log probs 存在显存池里。
- 或者 Training 阶段重新跑 reference forward（如果 reference 和 policy 的并行拓扑一致，直接复用数据流）。

**5. 梯度聚合**

Backward 后，slime 通过 Megatron 的 **DP All-Reduce**（或 ZeRO 的 Reduce-Scatter）聚合梯度。这是标准 Megatron 流程，slime 不做额外改动。

**一句话总结**：slime 的数据流是**"GPU 显存内闭环"**，从 prompt 注入到 rollout 生成到 reward 打分到 training forward，数据以 Megatron 兼容的 tensor 格式在显存池里流转，不落地 CPU。Megatron 提供 TP/PP/DP 的并行骨架，slime 负责把 RL 的"异构阶段"（生成、打分、训练）无缝接入这个骨架。Loss 计算在 DP 组内本地完成，跨 TP 组拼接 log prob，沿 PP stage 反向传播。

---

## Infra 第16题：VeRL / TRL / Unsloth / AReal / slime 你会选哪个？

### 前置知识：没有银弹，只有场景

框架选型不是选"最好"的，而是选**"最匹配你的约束"**的。约束维度：
- 模型规模（7B vs 70B vs 400B）
- 硬件预算（单卡 4090 vs 8 卡 A100 vs 256 卡 H100）
- 团队工程能力（能用 vs 能改 vs 能造）
- 任务类型（短文本偏好 vs 长代码推理 vs 多模态）
- 迭代速度（学术研究 vs 生产落地）

### 各框架定位

#### TRL（Transformers Reinforcement Learning）

**出身**：HuggingFace 官方生态。
**核心特点**：
- **易用性之王**：`PPOTrainer`, `DPOTrainer`, `GRPOTrainer` 都是几行代码搞定。
- **生态无缝**：和 `transformers`, `datasets`, `peft` 完全兼容，模型一键加载。
- **算法覆盖全**：PPO, DPO, IPO, KTO, RLOO, GRPO 都有实现。
- **分布式**：基于 `accelerate`，支持 FSDP/DeepSpeed，但主要是**数据并行**。

**短板**：
- **性能**：没有针对推理做深度优化（rollout 用原生 `transformers.generate`，无 continuous batching）。
- **规模天花板**：70B+ 模型或长序列时，显存和吞吐效率低。
- **异步支持弱**：同步训练为主，rollout 和 training 耦合。

**适合**：快速原型验证、论文复现、中小模型（<< 14B）、算法研究（试新 loss function）。

---

#### Unsloth

**出身**：社区开源，专注**推理和微调加速**。
**核心特点**：
- **速度极快**：手写优化 kernel，量化支持好，LoRA 微调比标准 HuggingFace 快 2~5 倍。
- **显存友好**：支持 4bit/8bit 量化，消费级显卡能跑大模型。
- **长文本支持**：对 RoPE 的优化让长序列推理更快。

**短板**：
- **RL 支持弱**：本质是推理/微调引擎，不是完整的 RL 训练框架。GRPO/PPO 的支持是后来附加的，且主要是**单卡/小规模**。
- **分布式**：无原生多机多卡 RL 支持。
- **黑盒感**：手写 kernel 多，深度定制困难。

**适合**：消费级硬件（单卡 4090/3090）、快速迭代小模型、LoRA 实验、预算极低的个人开发者。

---

#### VeRL（Vectorized / Versatile RL）

**出身**：面向大规模生产的工业级框架（字节/火山引擎等背景）。
**核心特点**：
- **推理引擎深度集成**：原生支持 vLLM/SGLang 做 rollout，continuous batching 和 prefix caching 开箱即用。
- **分布式设计**：支持 3D 并行（TP/PP/DP），适合 70B+ 模型。
- **异步支持**：rollout 和 training 可以分离，支持流式数据。
- **生产导向**：模型版本管理、checkpoint 自动同步、metrics 监控完善。

**短板**：
- **学习曲线陡峭**：配置复杂，需要理解并行策略、通信组、推理后端调参。
- **灵活性**：算法层面的定制（如自己改 loss、加新 reward）比 TRL 麻烦。
- **社区**：相对封闭，文档和社区支持不如 TRL。

**适合**：企业级生产部署、70B+ 模型、多机多卡、需要高吞吐和稳定性。

---

#### AReal

**出身**：强调异步和实时性（Async Real-time）。
**核心特点**：
- **Partial Rollout**：分段生成、分段训练，极低延迟。
- **异步架构**：rollout 和 training 完全解耦，staleness 容忍设计。
- **实时反馈**：适合需要快速响应的在线学习场景。

**短板**：
- **成熟度**：偏实验性架构，生态和文档不如 TRL/VeRL。
- **稳定性**：partial rollout 的 bootstrapping 引入偏差，长序列训练可能不稳定。
- **通用性**：为特定低延迟场景优化，不一定适合标准离线训练。

**适合**：在线 RL、实时交互系统（如对话机器人在线学习）、对延迟极度敏感的场景、研究 partial rollout 和异步训练。

---

#### slime

**出身**：强调流式数据流和 Megatron 集成。
**核心特点**：
- **数据流优化**：Zero-copy、GPU 内闭环，消除 CPU-GPU 搬运。
- **Megatron 原生**：深度绑定 Megatron-LM，TP/PP/DP 的通信原语无缝复用。
- **高吞吐**：面向超大规模集群（256+ 卡）优化，batch 处理和流水线重叠极致。

**短板**：
- **绑定 Megatron**：如果你不用 Megatron（比如用 FSDP/DeepSpeed），slime 的优势大打折扣。
- **复杂度**：数据流、显存池、流水线调度都是高度定制代码，调试困难。
- **灵活性**：为特定分布式拓扑优化，小规模反而笨重。

**适合**：超大规模训练（400B+ MoE）、已有 Megatron 基础设施、团队有分布式系统专家、追求极致吞吐。

---

### 选型决策树

```
1. 模型多大？
   ├─ < 14B → TRL 或 Unsloth
   └─ > 70B → VeRL 或 slime

2. 硬件多少？
   ├─ 单卡/单机 8 卡 → TRL（易用）或 Unsloth（速度）
   └─ 多机 64 卡+ → VeRL 或 slime

3. 核心痛点是什么？
   ├─ 快速验证算法 → TRL
   ├─ 消费级跑大模型 → Unsloth
   ├─ 生产级高吞吐 → VeRL
   ├─ 超低延迟/实时 → AReal
   └─ 超大规模 Megatron 集群 → slime

4. 团队能力？
   ├─ 算法研究为主 → TRL
   └─ 工程/系统为主 → VeRL / slime / AReal
```

### 我的选择（假设场景）

**场景 A：实验室复现 DeepSeek-R1，单机 8×A100，模型 32B**
- **选 TRL**。快速跑通 GRPO，验证算法。等 scale 到 70B 再迁移。

**场景 B：公司上线代码生成助手，模型 72B，需要日更模型，集群 64×H100**
- **选 VeRL**。稳定的分布式支持、vLLM 集成、生产监控，是工程落地的稳妥选择。

**场景 C：研究超长序列（128K+）的在线 RL，对延迟敏感**
- **选 AReal**。Partial rollout 是刚需，其他框架不支持。

**场景 D：训练 400B MoE，已有 Megatron 团队，追求极致效率**
- **选 slime**。数据流优化和 Megatron 深度集成是其他框架无法提供的。

**场景 E：个人开发者，1×4090，想微调 7B 模型做 RL**
- **选 Unsloth**。省下的显存和时间比框架功能更重要。

---

以上 6 题讲完。核心线索是：从 Long Context 下 Megatron 的序列并行与 FSDP 的参数分片如何各自重叠通信，到浮点非结合性导致的确定性噩梦，到 AReal 与 slime 对 rollout 瓶颈的时空维度分野，到异步 staleness 的 KL 度量与工程经验值，到 slime 的 GPU 内闭环数据流与 Megatron 的分布式骨架融合，最后到框架选型的场景化决策——这些题目串起来，本质上是在问：**当分布式 RL 训练从"能跑"走向"高效、稳定、可扩展"时，系统架构如何在时间（异步、延迟）、空间（并行、通信）、数据（流动、格式）三个维度上做权衡与取舍**。