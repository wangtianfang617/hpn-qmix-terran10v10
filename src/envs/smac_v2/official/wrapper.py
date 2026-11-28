import numpy as np

from .distributions import get_distribution
from .starcraft2 import StarCraft2Env
from .starcraft2_hxt import StarCraft2Env as StarCraft2EnvMoveWithFov
from envs.multiagentenv import MultiAgentEnv


class StarCraftCapabilityEnvWrapper(MultiAgentEnv):
    def __init__(self, **kwargs):
        # ------------------------------------------------------------------
        # 缺员(short-handed)实验相关配置：这些键只给 wrapper 使用，避免传给底层
        # StarCraft2Env（否则会因未知参数报错）。
        #   kill_ally_prob : [0,1] 每个 episode 开局击杀我方单位的概率。
        #                    0   = 永远满员(10v10)
        #                    0.5 = 一半回合满员、一半回合缺员(9v10)
        #                    1   = 永远缺员(9v10)
        #   kill_ally_num  : 每次开局击杀的我方单位数量(默认 1 → 9v10)
        # ------------------------------------------------------------------
        self.kill_ally_prob = float(kwargs.pop("kill_ally_prob", 0.0))
        self.kill_ally_num = int(kwargs.pop("kill_ally_num", 1))

        # 用 env 的 seed 同时驱动队伍/出生点分布与缺员击杀，保证在同一 seed 下
        # A/B 两个策略会在"同一批测试场景"上被评估(可复现)。
        self._seed = kwargs.get("seed", None)
        self._rng = np.random.default_rng(self._seed)

        self.distribution_config = kwargs["capability_config"]
        self.env_key_to_distribution_map = {}
        self._parse_distribution_config()
        change_fov_with_move = kwargs.pop("change_fov_with_move")
        self.env = StarCraft2EnvMoveWithFov(**kwargs) if change_fov_with_move else StarCraft2Env(**kwargs)
        assert (
                self.distribution_config.keys()
                == kwargs["capability_config"].keys()
        ), "Must give distribution config and capability config the same keys"

    def _parse_distribution_config(self):
        for env_key, config in self.distribution_config.items():
            if env_key == "n_units":
                continue
            config["env_key"] = env_key
            # add n_units key
            config["n_units"] = self.distribution_config["n_units"]
            # add seed key so that the random team/start-position generation is reproducible
            config["seed"] = self._seed
            distribution = get_distribution(config["dist_type"])(config)
            self.env_key_to_distribution_map[env_key] = distribution

    def reset(self):
        reset_config = {}
        for distribution in self.env_key_to_distribution_map.values():
            reset_config = {**reset_config, **distribution.generate()}

        self.env.reset(reset_config)
        self._maybe_kill_allies()
        # 击杀后重新获取观测/状态，确保返回的是"缺员后"的初始局面
        return self.env.get_obs(), self.env.get_state()

    def _maybe_kill_allies(self):
        """以 kill_ally_prob 的概率在开局击杀 kill_ally_num 名随机我方存活单位。

        击杀逻辑与 SMAC 内部处理单位死亡的方式保持一致：
          1. 通过 SC2 调试指令 _kill_units 真正移除单位；
          2. step + observe 让 SC2 同步击杀结果；
          3. update_units() 把被杀单位的 health 置 0；
          4. 将 death_tracker_ally 置 1，避免 reward_battle 把它当成"本步刚死"。
        被杀单位后续 obs 全 0、可用动作只剩 no-op，观测维度不变，因此同一模型
        可无缝在 10v10 与 9v10 之间切换。
        """
        if self.kill_ally_prob <= 0 or self.kill_ally_num <= 0:
            return
        if self._rng.random() >= self.kill_ally_prob:
            return

        alive_ids = [al_id for al_id, unit in self.env.agents.items() if unit.health > 0]
        if not alive_ids:
            return

        n_kill = min(self.kill_ally_num, len(alive_ids))
        kill_ids = self._rng.choice(np.asarray(alive_ids, dtype=np.int64),
                                    size=n_kill, replace=False).tolist()
        kill_tags = [self.env.agents[al_id].tag for al_id in kill_ids]
        self.env._kill_units(kill_tags)

        # 等待 SC2 真正移除被杀单位
        for _ in range(10):
            self.env._controller.step(1)
            self.env._obs = self.env._controller.observe()
            alive_tags = {u.tag for u in self.env._obs.observation.raw_data.units}
            if all(tag not in alive_tags for tag in kill_tags):
                break

        self.env.update_units()
        for al_id in kill_ids:
            self.env.death_tracker_ally[al_id] = 1

    def __getattr__(self, name):
        if hasattr(self.env, name):
            return getattr(self.env, name)
        else:
            raise AttributeError

    def get_obs(self):
        return self.env.get_obs()

    def get_state(self):
        return self.env.get_state()

    def get_avail_actions(self):
        return self.env.get_avail_actions()

    def get_env_info(self):
        return self.env.get_env_info()

    def get_obs_size(self):
        return self.env.get_obs_size()

    def get_state_size(self):
        return self.env.get_state_size()

    def get_total_actions(self):
        return self.env.get_total_actions()

    def get_capabilities(self):
        return self.env.get_capabilities()

    def get_obs_agent(self, agent_id):
        return self.env.get_obs_agent(agent_id)

    def get_avail_agent_actions(self, agent_id):
        return self.env.get_avail_agent_actions(agent_id)

    def render(self):
        return self.env.render()

    def step(self, actions):
        return self.env.step(actions)

    def get_stats(self):
        return self.env.get_stats()

    def full_restart(self):
        return self.env.full_restart()

    def save_replay(self):
        self.env.save_replay()

    def close(self):
        return self.env.close()
