# 实验脚本说明

本目录包含验证「HPN-QMIX 在 Terran 10v10 下的缺员泛化 + 恢复开销」两步实验所需的全部脚本。
所有脚本都从**项目根目录**运行（脚本内部会自动 `cd` 到根目录）。

## 统一入口 `protocol.py`

```bash
python experiments/protocol.py <子命令> [参数]
```

| 子命令 | 作用 |
|--------|------|
| `train` | 训练策略 A（满员）/ B（一半缺员）/ reference（缺员参照） |
| `eval` | 加载 checkpoint，在指定缺员概率下评估胜率（输出 JSON） |
| `finetune` | 从 checkpoint 出发缺员微调，输出里程碑胜率曲线（JSON） |

常用参数：`--alg hpn_qmix`、`--env-config sc2_v2_terran_10v10`、`--seed 12345`、`--cpu`（强制 CPU）。

---

## 第一步：提前练习能否解决缺员

### 1.1 训练两个策略（各 500 万环境步）

```bash
bash experiments/train_strategy_a.sh    # 策略 A：始终 10v10
bash experiments/train_strategy_b.sh    # 策略 B：一半 10v10、一半 9v10
```

训练完成后，checkpoint 保存在：
`results/models/<log_model_dir>/<unique_token>/<t_env>/`。

> 如何定位 `<unique_token>`：它是形如 `hpn_qmix__2026-...` 的目录（含时间戳）。
> 可用 `ls -t results/models/sc2_v2_10gen_terran-*/*/` 找到最新的一个。
> 传给 eval/finetune 脚本的是 **`<unique_token>` 这一层目录**（其下包含 `5000000/` 等数字目录）。

### 1.2 评估 J(0) 与满员胜率

```bash
# 在 9v10 下评估（J(0)）
bash experiments/eval_9v10.sh  results/models/.../<ckpt_a>   # A 的 J(0)
bash experiments/eval_9v10.sh  results/models/.../<ckpt_b>   # B 的 J(0)

# 在满员 10v10 下评估（看 B 提前练习的代价）
bash experiments/eval_10v10.sh results/models/.../<ckpt_a>
bash experiments/eval_10v10.sh results/models/.../<ckpt_b>
```

结果写入 `experiments/results/eval_9v10.json` / `eval_10v10.json`（每次会覆盖，请自行归档）。

> 「同一批测试场景」：eval 脚本固定 `--seed 12345`，配合 wrapper 里对队伍/出生点分布的 seed
> 注入，A/B 会以相同顺序生成相同的 9v10 场景与相同的击杀单位，保证对比公平。

---

## 第二步：缺员队能打多好 + 普通微调要学多久

### 2.1 参照策略（充足 9v10 训练）

```bash
bash experiments/reference_9v10.sh
```

训练完后用 `eval_9v10.sh` 得到参照胜率（该场景实际达到过的上限）。

### 2.2 缺员微调曲线（0 / 1万 / 5万 / 10万 / 50万 新增环境步）

```bash
bash experiments/finetune_a.sh results/models/.../<ckpt_a>
bash experiments/finetune_b.sh results/models/.../<ckpt_b>
```

输出 `experiments/results/finetune_A.json` / `finetune_B.json`，`curve` 字段包含各里程碑的
`new_env_steps` 与 `win_rate`。

### 2.3 绘图

```bash
python experiments/plot_curves.py \
    --curves experiments/results/finetune_A.json experiments/results/finetune_B.json \
    --labels "策略A(满员)" "策略B(提前练缺员)" \
    --reference <参照胜率> --ref-label "充足9v10训练参照" \
    --out experiments/results/recovery_curves.png
```

---

## 结果解读（对应研究假设）

设 `J(0)` 为缺员后、0 额外训练时的 9v10 胜率，参照胜率为 `R`：

- 若 **B 的 J(0) 显著高于 A**，说明「提前练习」确实帮助零样本应对缺员；
- 若 **A 微调 10 万步后仍远低于 R**，而 **R 本身很高**，说明九人队有能力打到 R，但已有策略难以
  在早期利用新经验接近该水平——这才是值得进一步研究「恢复速度」的现象；
- 若 **B 的 J(0) 已接近 R**，则此场景下继续研究恢复速度的空间很小。
