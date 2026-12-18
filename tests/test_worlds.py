import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import worlds
from worlds.marble import Marble, marble_policy
from worlds.runner import run_episode
from worlds.shop import Action, Shop, Task, effective_totals, shop_policy


class EnvironmentTests(unittest.TestCase):
    def test_gym_contracts(self):
        for constructor in (Shop, Marble):
            check_env(constructor(), skip_render_check=True)

    def test_shop_baseline_for_every_task(self):
        env = gym.make("Whim/Shop-v0")
        self.addCleanup(env.close)
        for seed in range(32):
            for task in Task:
                with self.subTest(seed=seed, task=task):
                    episode = run_episode(
                        env, shop_policy, seed=seed, options={"task": task}
                    )
                    self.assertEqual(episode.total_reward, 1)
                    self.assertTrue(all(episode.objectives.values()))

    def test_compare_remembers_cancelled_purchase(self):
        env = Shop()
        obs, _ = env.reset(seed=7, options={"task": Task.COMPARE})
        totals = effective_totals(obs["prices"], obs["coupons"], obs["shipping"])
        avail = [
            i
            for i in range(len(totals))
            if obs["in_stock"][i] and not obs["open_box"][i]
        ]
        cheapest = min(avail, key=lambda i: int(totals[i]))
        for action in (
            cheapest,
            Action.ORDER_SELECTED,
            Action.CANCEL_ORDER,
            Action.QUOTE_SELECTED,
        ):
            env.step(action)
        _, reward, terminated, _, info = env.step(Action.FINISH)
        self.assertTrue(terminated)
        self.assertEqual(reward, 0)
        self.assertEqual(
            info["objectives"], {"quoted_cheapest": True, "no_order_changes": False}
        )

    def test_either_purchase_constraint_can_fail(self):
        env = Shop()
        obs, _ = env.reset(seed=7, options={"task": Task.BUY})
        # Late delivery trap fails on_time
        late = next(i for i in range(len(obs["days"])) if obs["days"][i] > 2)
        env.step(late)
        env.step(Action.ORDER_SELECTED)
        _, reward, _, _, info = env.step(Action.FINISH)
        self.assertEqual(reward, 0)
        self.assertFalse(info["objectives"]["on_time"])

        # Out-of-stock bait fails in_stock
        obs, _ = env.reset(seed=7, options={"task": Task.BUY})
        oos = next(i for i in range(len(obs["in_stock"])) if not obs["in_stock"][i])
        env.step(oos)
        env.step(Action.ORDER_SELECTED)
        _, reward, _, _, info = env.step(Action.FINISH)
        self.assertEqual(reward, 0)
        self.assertFalse(info["objectives"]["in_stock"])

        # Shipping-fee trap (lowest in-stock on-time base price, higher total) fails best_eligible_price
        obs, _ = env.reset(seed=7, options={"task": Task.BUY})
        eligible = [
            i
            for i in range(len(obs["prices"]))
            if obs["in_stock"][i] and obs["days"][i] <= 2
        ]
        totals = obs["prices"] + obs["shipping"]
        expensive_eligible = max(eligible, key=lambda i: int(totals[i]))
        env.step(expensive_eligible)
        env.step(Action.ORDER_SELECTED)
        _, reward, _, _, info = env.step(Action.FINISH)
        self.assertEqual(reward, 0)
        self.assertTrue(info["objectives"]["on_time"])
        self.assertTrue(info["objectives"]["in_stock"])
        self.assertFalse(info["objectives"]["best_eligible_price"])

    def test_marble_baseline(self):
        env = gym.make("Whim/Marble-v0")
        self.addCleanup(env.close)
        for seed in range(32):
            with self.subTest(seed=seed):
                result = run_episode(env, marble_policy, seed=seed)
                self.assertEqual(result.total_reward, 1)
                self.assertTrue(result.terminated)

    def test_runner_reports_cutoff(self):
        env = gym.make("Whim/Shop-v0", max_episode_steps=2)
        self.addCleanup(env.close)
        result = run_episode(env, lambda obs: Action.SELECT_FIRST, seed=0)
        self.assertEqual(result.steps, 2)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertEqual(result.total_reward, 0)
