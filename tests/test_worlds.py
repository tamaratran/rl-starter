import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import worlds
from worlds.marble import Marble, marble_policy
from worlds.runner import run_episode
from worlds.shop import Action, Shop, Task, shop_policy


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
                    episode = run_episode(env, shop_policy, seed=seed, options={"task": task})
                    self.assertEqual(episode.total_reward, 1)
                    self.assertTrue(all(episode.objectives.values()))

    def test_compare_remembers_cancelled_purchase(self):
        env = Shop()
        obs, _ = env.reset(seed=7, options={"task": Task.COMPARE})
        cheapest = int(obs["prices"].argmin())
        for action in (cheapest, Action.ORDER_SELECTED, Action.CANCEL_ORDER,
                       Action.QUOTE_SELECTED):
            env.step(action)
        _, reward, terminated, _, info = env.step(Action.FINISH)
        self.assertTrue(terminated)
        self.assertEqual(reward, 0)
        self.assertEqual(info["objectives"], {"quoted_cheapest": True, "no_order_changes": False})

    def test_either_purchase_constraint_can_fail(self):
        env = Shop()
        for seed in range(64):
            obs, _ = env.reset(seed=seed, options={"task": Task.BUY})
            cheapest = int(obs["prices"].argmin())
            if obs["days"][cheapest] > 2:
                break
        else:
            self.fail("No late cheap offer in test scenarios")
        env.step(cheapest)
        env.step(Action.ORDER_SELECTED)
        _, reward, _, _, info = env.step(Action.FINISH)
        self.assertEqual(reward, 0)
        self.assertFalse(info["objectives"]["on_time"])

        for seed in range(64):
            obs, _ = env.reset(seed=seed, options={"task": Task.BUY})
            if max(obs["days"]) <= 2:
                break
        else:
            self.fail("No scenario with two on-time offers")
        env.step(int(obs["prices"].argmax()))
        env.step(Action.ORDER_SELECTED)
        _, reward, _, _, info = env.step(Action.FINISH)
        self.assertEqual(reward, 0)
        self.assertTrue(info["objectives"]["on_time"])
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
