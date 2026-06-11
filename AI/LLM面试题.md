### [[算法部分]]

1. 为什么要用Actor-Critic而不是纯Critic？
2. KL散度和交叉熵、MLE的关系？
3. 不同RL场景应该如何设计Reward？
4. 如何理解RL中的importance sampling / rejection sampling等monte carlo方法？
5. PPO/GRPO的advantage是怎么算的，为什么要减去baseline，这里一定要除以std吗？
6. RL training和test-time scaling各自是如何explore的？
7. PPO是如何clip的，为什么要取min，不clip会怎么样，CISPO是怎么做的
8. GRPO为什么加上KL散度，KL散度怎么计算，为什么DAPO、GSPO又去掉了KL散度？
9. 在LLM训练时，如果不小心多All Reduce了几次loss，会发生什么？
10. DPO的reward是什么，会不会reward hacking，如何解决？
11. 有哪些解决MoE训练不一致问题的算法，各自是什么原理？
12. RL训练时，group size / learning rate / ppo epoch / generation length如何设置？
13. 相比GRPO，Dr.GRPO / DAPO / GSPO / CISPO / SAPO / DPPO / MaxRL / SimKO是如何改进的，各自又有什么缺点？
14. TRPO / DPO / AReal是如何用trust region约束RL objective的
15. RL能否拓展LLM的能力边界？
16. 结合ProRL等工作，谈谈如何scale RL训练边界？
17. OPD相比于传统RL/SFT的改进，有哪些OPD的应用？
18. LLM推理能力是在哪一个训练阶段产生的？
19. DeepSeek R1到V3.2 / V4，RL部分有哪些改进，MoE RL有什么不同？

---

### [[Infra部分]]

1. 不考虑cpu offload，GRPO训练时显存里有几个模型，考虑了能省多少显存？
2. 分布式推理：KV cache传输优化、多卡通信优化策略
3. INT8与FP8优劣对比，训练分别用什么精度
4. RL rollout中的长尾问题是什么，有哪些解决方案？
5. continuous batching在RL训练时会有什么问题，vLLM和SGLang的区别？
6. vLLM / SGLang怎么看利用率，KV cache在训练里的利用率怎么看？
7. 多机多卡RL训练时如何实现反向传播？
8. RL训练有哪些异步框架，解决了同步训练的什么问题？
9. AReal或者其他partially rollout框架，在rollout时，会不会保存之前policy的KV cache？
10. MoE的EP对throughput的影响
11. Long context场景下的compute-communication overlap，megatron和fsdp各自的parallelism
12. 确定性模式怎么开，什么是batch invariance，是什么导致的，有没有atom add，atom add能解决吗？
13. AReal和slime对RL rollout bottleneck的理解有什么不同？
14. full async staleness怎么看，训练时大概是多少？
15. slime里data怎么流，megatron怎么结合，loss怎么算？
16. VeRL / TRL / Unsloth / AReal / slime你会选哪个？

---

总计 **35 题**（算法 19 题 + Infra 16 题）。