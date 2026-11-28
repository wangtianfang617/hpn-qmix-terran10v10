# HPN-QMIX · Terran 10v10 缺员恢复 / 泛化实验

基于 [pymarl3](https://github.com/tjuHaoXiaotian/pymarl3)（ICLR 2023 论文
*Boosting Multi-Agent Reinforcement Learning via Permutation Invariant and Permutation Equivariant Networks*）构建的
**HPN-QMIX** 实验项目，用于研究：

> 现有 HPN-QMIX 策略在 **Terran 10v10** 下，面对「缺员（9v10）」时的**泛化能力**，
> 以及缺员后**恢复到缺员场景最高性能所需的开销**。

---

## 1. 什么是 HPN-QMIX

- **HPN = Hyper Policy Network（超网络策略网络）**：用超网络（hypernetwork）为每个输入实体
  （敌方单位 / 友方单位）生成独立的权重矩阵，天然具备**置换不变（permutation invariant）**与
  **置换等变（permutation equivariant）**性质，因此能稳健处理**可变数量的实体**（单位数量、出生点、
  单位类型随机）。
- **HPN-QMIX**：把 HPN 作为 agent 网络，替换 QMIX 中标准的 RNN agent，再接入 QMIX 混合网络。
  本仓库 `src/config/algs/hpn_qmix.yaml` 即为官方实现（mac=`hpn_mac`，agent=`hpns_rnn`，mixer=`qmix`）。

> 注：HPN 与「Heterogeneous Policy Network（异构策略网络）」无关；这里的 HPN 是超网络策略网络，
> 且 agent 网络在所有智能体之间**共享参数**，靠超网络保证置换不变/等变。

---

## 2. 环境：SMAC-V2 Terran 10v10

- 地图：`10gen_terran`（`src/envs/smac_v2/official/maps/smac_maps.py`），**我方 10 单位 vs 敌方 10 单位**，均为 Terran。
- 单位类型随机生成：marine(0.45) / marauder(0.45) / medivac(0.1)；出生点为 `surrounded_and_reflect` 随机。
- SMAC-V1/V2 官方代码与地图**已内置**在 `src/envs/` 下，无需单独安装 `smac`/`smacv2` 包。

配置文件：`src/config/envs/sc2_v2_terran_10v10.yaml`（`n_units=10`，`n_enemies=10`）。

### 缺员（short-handed）机制

在同一张 10v10 图上，**开局随机击杀一名我方存活单位**即可得到 9v10，观测维度不变
（被杀单位 obs 全 0、可用动作只剩 no-op），因此同一模型可无缝在 10v10 与 9v10 间切换。

通过两个 `env_args` 参数控制（在 `src/envs/smac_v2/official/wrapper.py` 中实现）：

| 参数 | 含义 | 取值 |
|------|------|------|
| `kill_ally_prob` | 每个 episode 开局击杀我方单位的概率 | `0.0` 满员 / `0.5` 一半缺员 / `1.0` 全缺员 |
| `kill_ally_num` | 每次击杀的我方单位数量 | 默认 `1`（→ 9v10） |

同时给随机队伍/出生点分布接入了 env `seed`，保证相同 seed 下 A/B 两个策略会落在**同一批测试场景**上。

---

## 3. 安装

> 依赖与 StarCraft II 都**不必现在装**，但跑实验前需要按下面步骤准备环境。

```bash
# 1) 安装 StarCraft II 4.10 并拷贝 SMAC 地图（Linux）
chmod +x install_sc2.sh
./install_sc2.sh

# 2) 安装 Python 依赖（PyTorch 请按本机 CUDA 版本调整）
#    推荐新建 conda 环境：conda create -n pymarl python=3.8 -y && conda activate pymarl
chmod +x install_dependencies.sh
./install_dependencies.sh
# 或直接：
pip install -r requirements.txt
```

---

## 4. 快速开始

训练一个标准 HPN-QMIX（满员 10v10，5M 环境步）：

```bash
python experiments/protocol.py train --strategy A --seed 12345
```

评估某个 checkpoint 在 9v10 下的胜率：

```bash
python experiments/protocol.py eval --checkpoint results/models/.../<unique_token> --kill-ally-prob 1.0 --test-nepisode 32
```

> 也可以直接用官方入口跑（等价于满员训练）：
> `python src/main.py --config=hpn_qmix --env-config=sc2_v2_terran_10v10 with env_args.kill_ally_prob=0.0`

---

## 5. 实验协议（两步）

完整脚本见 [`experiments/`](experiments/) 与 [`experiments/README.md`](experiments/README.md)。核心流程：

**第一步：提前练习能否解决缺员**

| 策略 | 训练方式 | kill_ally_prob |
|------|----------|----------------|
| A | 始终 10v10 | `0.0` |
| B | 一半 10v10、一半 9v10 | `0.5` |

两者都在 **500 万环境步**下训练；随后在同一批 9v10 测试场景上（冻结参数）评估胜率 `J(0)`，
并各测一次满员胜率（看 B 的「提前练习」付出了什么代价）。

**第二步：缺员队能打多好 + 普通微调要学多久**

- A、B 各自从 checkpoint 出发，在缺员条件下继续训练；
- 记录 **0 / 1万 / 5万 / 10万 / 50万** 新增环境步时的 9v10 胜率，画出两条曲线；
- 另训练一个**充足 9v10 的参照策略**，得到该场景实际达到过的胜率上限。

```bash
# 训练
bash experiments/train_strategy_a.sh
bash experiments/train_strategy_b.sh
bash experiments/reference_9v10.sh

# 评估 J(0) 与满员胜率（<ckpt> 为 results/models/.../<unique_token> 目录）
bash experiments/eval_9v10.sh  <ckpt_a>   # A 的 J(0)
bash experiments/eval_10v10.sh <ckpt_a>   # A 的满员胜率
bash experiments/eval_9v10.sh  <ckpt_b>   # B 的 J(0)
bash experiments/eval_10v10.sh <ckpt_b>   # B 的满员胜率

# 微调曲线
bash experiments/finetune_a.sh <ckpt_a>
bash experiments/finetune_b.sh <ckpt_b>

# 绘图（参照胜率从 reference 的 eval_9v10 得到）
python experiments/plot_curves.py \
    --curves experiments/results/finetune_A.json experiments/results/finetune_B.json \
    --labels "策略A(满员)" "策略B(提前练缺员)" \
    --reference <参照胜率> --ref-label "充足9v10训练参照" \
    --out experiments/results/recovery_curves.png
```

---

## 6. 目录结构

```
hpn-qmix-terran10v10/
├── README.md
├── requirements.txt
├── install_sc2.sh                  # 安装 StarCraft II + 拷贝地图
├── install_dependencies.sh         # 安装 PyTorch 与 Python 依赖
├── obs_config.json                 # SMAC 观测维度参考
├── src/                            # pymarl3 源码（含 HPN-QMIX/VDN、SMAC-V1/V2）
│   ├── config/
│   │   ├── algs/hpn_qmix.yaml      # HPN-QMIX 配置
│   │   └── envs/sc2_v2_terran_10v10.yaml   # Terran 10v10 + 缺员开关（新增）
│   ├── envs/smac_v2/official/wrapper.py    # 缺员击杀机制（修改）
│   └── ...
└── experiments/
    ├── protocol.py                 # 训练/评估/微调/参照 统一入口
    ├── plot_curves.py              # 恢复曲线绘图
    ├── train_strategy_{a,b}.sh
    ├── reference_9v10.sh
    ├── eval_{9v10,10v10}.sh
    ├── finetune_{a,b}.sh
    └── README.md
```

---

## 7. 主要改动 vs 上游 pymarl3

1. `src/envs/smac_v2/official/wrapper.py`：新增 `kill_ally_prob` / `kill_ally_num` 缺员击杀 + 分布 seed 注入。
2. `src/envs/smac_v2/official/distributions.py`：随机分布改用可复现的 `default_rng(seed)`。
3. `src/config/envs/sc2_v2_terran_10v10.yaml`：新增 10v10 配置（上游默认是 `n_units=5` 的 5v5）。
4. `experiments/`：新增两步实验的编排脚本与绘图。

---

## 8. 引用

上游工作：

```bibtex
@article{hao2022api,
  title={Boosting Multi-Agent Reinforcement Learning via Permutation Invariant and Permutation Equivariant Networks},
  author={Hao Xiaotian, Hao Jianye, Mao Hangyu, Wang Weixun, Yang Yaodong, Li Dong, Zheng Yan, Wang Zhen},
  journal={The Eleventh International Conference on Learning Representations},
  year={2023}
}
```
