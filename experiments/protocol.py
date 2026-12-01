"""HPN-QMIX Terran 10v10 缺员恢复/泛化 实验协议。

提供 4 个子命令，完整覆盖研究任务的两步实验：

  python protocol.py train      --strategy A|B|reference   # 训练(满员/一半缺员/参照)
  python protocol.py eval       --checkpoint <dir>         # 单点评估，输出胜率
  python protocol.py finetune   --checkpoint <dir>         # 缺员微调 + 里程碑胜率曲线
  python protocol.py reference  --checkpoint-free           # 充足 9v10 训练作为参照(等价 train --strategy reference)

所有命令都复用 pymarl3 的组件(不依赖 sacred)，训练/评估/微调逻辑与
src/run/run.py 保持一致；新增的"缺员击杀"通过 env_args.kill_ally_prob 控制。

用法示例见 experiments/README.md 与各 .sh 脚本。
"""
import argparse
import collections
import json
import logging
import os
import random
import sys
import time
from copy import deepcopy
from types import SimpleNamespace as SN

import numpy as np
import torch as th
import yaml

# 将 src 目录加入搜索路径，以便 import pymarl3 的模块
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from envs import REGISTRY as env_REGISTRY          # noqa: E402
from runners import REGISTRY as r_REGISTRY         # noqa: E402
from controllers import REGISTRY as mac_REGISTRY   # noqa: E402
from learners import REGISTRY as le_REGISTRY       # noqa: E402
from components.episode_buffer import ReplayBuffer # noqa: E402
from components.transforms import OneHot           # noqa: E402
from utils.logging import Logger                   # noqa: E402


# --------------------------------------------------------------------------- #
# 配置加载
# --------------------------------------------------------------------------- #
def _recursive_update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.Mapping):
            d[k] = _recursive_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def _load_yaml(path):
    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_config(alg, env_config):
    """加载 default.yaml + algs/<alg>.yaml + envs/<env_config>.yaml。"""
    cfg_dir = os.path.join(SRC_DIR, "config")
    cfg = _load_yaml(os.path.join(cfg_dir, "default.yaml"))
    cfg = _recursive_update(cfg, _load_yaml(os.path.join(cfg_dir, "algs", f"{alg}.yaml")))
    cfg = _recursive_update(cfg, _load_yaml(os.path.join(cfg_dir, "envs", f"{env_config}.yaml")))
    return cfg


def build_args(config, overrides=None):
    """把配置字典转成 SimpleNamespace，并补齐运行所需字段。"""
    cfg = deepcopy(config)
    if overrides:
        cfg = _recursive_update(cfg, overrides)

    args = SN(**cfg)
    if args.use_cuda and not th.cuda.is_available():
        args.use_cuda = False
        logging.getLogger().warning("CUDA 不可用，已切换为 CPU。")
    args.device = "cuda" if args.use_cuda else "cpu"
    args.unique_token = "{}__{}".format(args.name, time.strftime("%Y-%m-%d_%H-%M-%S"))

    # 保证 env 与算法使用同一个 seed
    seed = getattr(args, "seed", None)
    if seed is not None:
        args.env_args["seed"] = seed

    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
    th.backends.cudnn.deterministic = True


# --------------------------------------------------------------------------- #
# runner / mac / learner 搭建(与 src/run/run.py::run_sequential 一致)
# --------------------------------------------------------------------------- #
def build_runner_and_learner(args, logger):
    runner = r_REGISTRY[args.runner](args=args, logger=logger)
    env_info = runner.get_env_info()

    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.obs_shape = env_info["obs_shape"]
    if args.env in ["sc2", "sc2_v2"]:
        args.output_normal_actions = env_info["n_normal_actions"]
    args.n_enemies = env_info["n_enemies"]
    args.n_allies = env_info["n_allies"]
    args.state_ally_feats_size = env_info["state_ally_feats_size"]
    args.state_enemy_feats_size = env_info["state_enemy_feats_size"]
    args.obs_component = env_info["obs_component"]
    args.state_component = env_info["state_component"]
    args.map_type = env_info["map_type"]
    args.agent_own_state_size = env_info["state_ally_feats_size"]

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "probs": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.float},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    buffer = ReplayBuffer(
        scheme, groups, args.buffer_size, env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu" if args.buffer_cpu_only else args.device,
    )
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)
    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
    if args.use_cuda:
        learner.cuda()
    return runner, buffer, learner


def find_checkpoint_dir(checkpoint_path, load_step=0):
    """在 checkpoint_path 下找出要加载的模型目录(按 timestep 命名)。"""
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(f"checkpoint 目录不存在: {checkpoint_path}")
    timesteps = []
    for name in os.listdir(checkpoint_path):
        full = os.path.join(checkpoint_path, name)
        if os.path.isdir(full) and name.isdigit():
            timesteps.append(int(name))
    if not timesteps:
        raise FileNotFoundError(f"{checkpoint_path} 下没有按 timestep 命名的模型目录")
    if load_step == 0:
        chosen = max(timesteps)
    else:
        chosen = min(timesteps, key=lambda x: abs(x - load_step))
    return os.path.join(checkpoint_path, str(chosen)), chosen


def load_checkpoint(args, runner, learner, checkpoint_path, load_step=0):
    model_dir, chosen_step = find_checkpoint_dir(checkpoint_path, load_step)
    logging.getLogger().info(f"加载模型: {model_dir}")
    learner.load_models(model_dir)
    runner.t_env = chosen_step
    return chosen_step


# --------------------------------------------------------------------------- #
# 评估与训练循环
# --------------------------------------------------------------------------- #
def get_env_cumulative_stats(runner):
    """读取各 env worker 的累计胜负统计(不会被 runner 清空)。"""
    wins, games = 0, 0
    for conn in runner.parent_conns:
        conn.send(("get_stats", None))
    for conn in runner.parent_conns:
        s = conn.recv()
        wins += s.get("battles_won", 0)
        games += s.get("battles_game", 0)
    return wins, games


def evaluate_winrate(args, runner, test_nepisode=None):
    """运行 test_nepisode 个测试 episode，返回 (胜率, 胜场, 总局数)。

    用 env 的累计胜负统计做差值，避免 runner.test_stats 在凑满 test_nepisode
    后被 _log() 清空导致胜率恒为 0 的问题。
    """
    n = test_nepisode if test_nepisode is not None else args.test_nepisode
    n_runs = max(1, n // runner.batch_size)
    wins_before, games_before = get_env_cumulative_stats(runner)
    with th.no_grad():
        for _ in range(n_runs):
            runner.run(test_mode=True)
    wins_after, games_after = get_env_cumulative_stats(runner)
    wins = wins_after - wins_before
    total = games_after - games_before
    win_rate = wins / total if total > 0 else 0.0
    return win_rate, wins, total


def save_model(args, learner, runner):
    save_path = os.path.join(
        args.local_results_path, "models", args.log_model_dir,
        args.unique_token, str(runner.t_env),
    )
    os.makedirs(save_path, exist_ok=True)
    learner.save_models(save_path)
    return save_path


def _log_model_dir(args):
    """复刻 src/run/run.py 中 log_model_dir 的生成逻辑。"""
    env_name = args.env
    logdir = env_name
    if env_name in ["sc2", "sc2_v2"]:
        logdir = os.path.join(
            "{}_{}-obs_aid={}-obs_act={}".format(
                logdir, args.env_args["map_name"], int(args.obs_agent_id), int(args.obs_last_action)
            )
        )
        if env_name == "sc2_v2":
            logdir = logdir + "-conic_fov={}".format(
                "1-change_fov_by_move={}".format(int(args.env_args["change_fov_with_move"]))
                if args.env_args["conic_fov"] else "0"
            )
    logdir = os.path.join(logdir, "algo={}-agent={}".format(args.name, args.agent),
                          "env_n={}".format(args.batch_size_run))
    if args.name in ["hpn_vdn", "hpn_qmix", "hpn_qplex"]:
        logdir = os.path.join(logdir,
                              "head_n={}-mixer={}-hpn_hyperdim={}-acti={}".format(
                                  args.hpn_head_num, args.mixer, args.hpn_hyper_dim,
                                  args.hpn_hyper_activation))
    logdir = os.path.join(logdir,
                          "rnn_dim={}-2bs={}_{}-tdlambda={}-epdec_{}={}k".format(
                              args.rnn_hidden_dim, args.buffer_size, args.batch_size,
                              args.td_lambda, args.epsilon_finish,
                              args.epsilon_anneal_time // 1000))
    logdir = os.path.join(logdir, "kill_prob={}".format(args.env_args.get("kill_ally_prob", 0.0)))
    return logdir


def train_loop(args, runner, buffer, learner, logger, milestones=None,
               milestone_eval_nepisode=None):
    """训练主循环。

    milestones: list[int]，在这些 t_env(绝对环境步)处额外评估胜率并记录。
                传入 None 表示只按 test_interval 周期测试，不记录里程碑曲线。
    返回: 若 milestones 给定，则返回 [(t_env, win_rate, wins, total), ...]
    """
    args.log_model_dir = _log_model_dir(args)

    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    milestone_points = []
    milestone_queue = collections.deque(sorted(milestones)) if milestones else None

    while runner.t_env <= args.t_max:
        with th.no_grad():
            episode_batch = runner.run(test_mode=False)
            if episode_batch.batch_size > 0:
                buffer.insert_episode_batch(episode_batch)
            episode += args.batch_size_run

        if buffer.can_sample(args.batch_size):
            episode_sample = buffer.sample(args.batch_size)
            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            learner.train(episode_sample, runner.t_env, episode)
            del episode_sample

        # 周期测试
        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:
            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            last_test_T = runner.t_env
            with th.no_grad():
                for _ in range(n_test_runs):
                    runner.run(test_mode=True)

        # 里程碑评估(用于缺员恢复曲线)
        if milestone_queue and runner.t_env >= milestone_queue[0]:
            target = milestone_queue.popleft()
            wr, wins, total = evaluate_winrate(args, runner, milestone_eval_nepisode)
            milestone_points.append((target, wr, wins, total))
            logger.console_logger.info(
                f"[里程碑] t_env={target} 胜率={wr:.4f} ({wins}/{total})")

        # 保存模型
        if args.save_model and (
                runner.t_env - model_save_time >= args.save_model_interval
                or runner.t_env >= args.t_max):
            model_save_time = runner.t_env
            save_model(args, learner, runner)
            logger.console_logger.info(f"已保存模型 @ t_env={runner.t_env}")

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.log_stat("episode_in_buffer", buffer.episodes_in_buffer, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    return milestone_points


# --------------------------------------------------------------------------- #
# 子命令实现
# --------------------------------------------------------------------------- #
def cmd_train(args, logger):
    seed_everything(args.seed)
    runner, buffer, learner = build_runner_and_learner(args, logger)
    logger.console_logger.info(f"开始训练 {args.name} (kill_ally_prob={args.env_args['kill_ally_prob']})")
    train_loop(args, runner, buffer, learner, logger)
    runner.close_env()
    logger.console_logger.info("训练完成")


def cmd_eval(args, logger):
    base_seed = args.seed
    n_seeds = getattr(args, "n_seeds", 1)
    seeds = [base_seed + i for i in range(n_seeds)]
    args.batch_size_run = 1  # 评估固定用单环境顺序运行，保证可复现

    per_seed = []
    for seed in seeds:
        args.seed = seed
        args.env_args["seed"] = seed
        seed_everything(seed)
        runner, _, learner = build_runner_and_learner(args, logger)
        load_checkpoint(args, runner, learner, args.checkpoint_path, args.load_step)
        wr, wins, total = evaluate_winrate(args, runner, args.test_nepisode)
        per_seed.append({"seed": seed, "wins": wins, "total": total, "win_rate": wr})
        logger.console_logger.info(f"[eval] seed={seed}: win_rate={wr:.4f} ({wins}/{total})")
        runner.close_env()

    total_wins = sum(r["wins"] for r in per_seed)
    total_episodes = sum(r["total"] for r in per_seed)
    mean_wr = total_wins / total_episodes if total_episodes > 0 else 0.0

    result = {
        "checkpoint": args.checkpoint_path,
        "load_step": args.load_step,
        "kill_ally_prob": args.env_args["kill_ally_prob"],
        "test_nepisode": args.test_nepisode,
        "n_seeds": n_seeds,
        "seeds": seeds,
        "per_seed": per_seed,
        "mean_win_rate": mean_wr,
        "mean_wins": total_wins,
        "mean_total": total_episodes,
    }
    print(json.dumps(result, indent=2))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        logger.console_logger.info(f"胜率已写入 {args.out_json}")


def cmd_finetune(args, logger):
    seed_everything(args.seed)
    runner, buffer, learner = build_runner_and_learner(args, logger)

    # 绝对里程碑 = 微调起点 + 新增环境步
    budget = args.budget
    milestones_rel = [0] + args.milestones  # args.milestones 如 [10000, 50000, 100000, 500000]
    base_step = load_checkpoint(args, runner, learner, args.checkpoint_path, args.load_step)
    milestones_abs = [base_step + m for m in milestones_rel]

    # t_max = 微调起点 + 预算
    args.t_max = base_step + budget

    # 先记录 step 0 的胜率 J(0)
    results = []
    if 0 in milestones_rel:
        wr, wins, total = evaluate_winrate(args, runner, args.test_nepisode)
        results.append({"t_env": base_step, "new_env_steps": 0, "win_rate": wr,
                        "wins": wins, "total": total})
        logger.console_logger.info(f"[J(0)] new_env_steps=0 胜率={wr:.4f} ({wins}/{total})")
        milestones_abs = [m for m in milestones_abs if m > base_step]

    logger.console_logger.info(
        f"开始缺员微调: 起点 t_env={base_step}, 预算={budget} 新增环境步")
    curve = train_loop(args, runner, buffer, learner, logger,
                       milestones=milestones_abs,
                       milestone_eval_nepisode=args.test_nepisode)

    for t_env, wr, wins, total in curve:
        results.append({"t_env": t_env, "new_env_steps": t_env - base_step,
                        "win_rate": wr, "wins": wins, "total": total})

    out = {
        "base_checkpoint": args.checkpoint_path,
        "base_step": base_step,
        "kill_ally_prob": args.env_args["kill_ally_prob"],
        "curve": results,
    }
    print(json.dumps(out, indent=2))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        logger.console_logger.info(f"曲线已写入 {args.out_json}")
    runner.close_env()


# --------------------------------------------------------------------------- #
# 命令行入口
# --------------------------------------------------------------------------- #
def make_parser():
    p = argparse.ArgumentParser(description="HPN-QMIX Terran 10v10 缺员实验协议")
    p.add_argument("--alg", default="hpn_qmix")
    p.add_argument("--env-config", default="sc2_v2_terran_10v10")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--cpu", action="store_true", default=False,
                   help="强制使用 CPU(默认跟随 yaml 的 use_cuda，无 GPU 时自动回退)")

    def _add_common(subp):
        # let global args (--alg/--env-config/--seed/--cpu) also appear after the subcommand
        subp.add_argument("--alg", default=argparse.SUPPRESS)
        subp.add_argument("--env-config", default=argparse.SUPPRESS)
        subp.add_argument("--seed", type=int, default=argparse.SUPPRESS)
        subp.add_argument("--cpu", action="store_true", default=argparse.SUPPRESS)

    sub = p.add_subparsers(dest="command", required=True)

    # train
    pt = sub.add_parser("train", help="训练策略 A(满员)/B(一半缺员)/reference(缺员参照)")
    _add_common(pt)
    pt.add_argument("--strategy", choices=["A", "B", "reference"], required=True)
    pt.add_argument("--t-max", type=int, default=None)
    pt.add_argument("--save-model-interval", type=int, default=None)
    pt.set_defaults(func="train")

    # eval
    pe = sub.add_parser("eval", help="加载 checkpoint 评估胜率")
    _add_common(pe)
    pe.add_argument("--checkpoint", required=True)
    pe.add_argument("--load-step", type=int, default=0)
    pe.add_argument("--kill-ally-prob", type=float, default=1.0)
    pe.add_argument("--test-nepisode", type=int, default=None)
    pe.add_argument("--n-seeds", type=int, default=1, help="评估多个 seed 取平均（从 --seed 开始连续递增）")
    pe.add_argument("--out-json", default=None)
    pe.set_defaults(func="eval")

    # finetune
    pf = sub.add_parser("finetune", help="缺员微调并输出胜率曲线")
    _add_common(pf)
    pf.add_argument("--checkpoint", required=True)
    pf.add_argument("--load-step", type=int, default=0)
    pf.add_argument("--budget", type=int, default=500000)
    pf.add_argument("--milestones", type=int, nargs="+", default=[10000, 50000, 100000, 500000])
    pf.add_argument("--kill-ally-prob", type=float, default=1.0)
    pf.add_argument("--test-nepisode", type=int, default=None)
    pf.add_argument("--out-json", default=None)
    pf.set_defaults(func="finetune")

    return p


def main():
    parser = make_parser()
    cli = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s %(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logger = Logger(logging.getLogger())

    config = load_config(cli.alg, cli.env_config)
    overrides = {"seed": cli.seed}
    if cli.cpu:
        overrides["use_cuda"] = False

    if cli.command == "train":
        strategy = cli.strategy
        if strategy == "A":
            kill_prob = 0.0
        elif strategy == "B":
            kill_prob = 0.5
        else:  # reference
            kill_prob = 1.0
        overrides["env_args"] = {"kill_ally_prob": kill_prob}
        if cli.t_max is not None:
            overrides["t_max"] = cli.t_max
        if cli.save_model_interval is not None:
            overrides["save_model_interval"] = cli.save_model_interval
        args = build_args(config, overrides)
        cmd_train(args, logger)

    elif cli.command == "eval":
        overrides["env_args"] = {"kill_ally_prob": cli.kill_ally_prob}
        overrides["checkpoint_path"] = cli.checkpoint
        overrides["load_step"] = cli.load_step
        if cli.test_nepisode is not None:
            overrides["test_nepisode"] = cli.test_nepisode
        args = build_args(config, overrides)
        args.out_json = cli.out_json
        args.n_seeds = cli.n_seeds
        cmd_eval(args, logger)

    elif cli.command == "finetune":
        overrides["env_args"] = {"kill_ally_prob": cli.kill_ally_prob}
        overrides["checkpoint_path"] = cli.checkpoint
        overrides["load_step"] = cli.load_step
        if cli.test_nepisode is not None:
            overrides["test_nepisode"] = cli.test_nepisode
        args = build_args(config, overrides)
        args.budget = cli.budget
        args.milestones = cli.milestones
        args.out_json = cli.out_json
        cmd_finetune(args, logger)


if __name__ == "__main__":
    main()
