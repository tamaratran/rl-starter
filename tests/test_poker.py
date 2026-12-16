import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import worlds  # noqa: F401
from worlds.poker import HEIGHT, WIDTH, PokerShowdown
from worlds.poker.eval_cards import evaluate_hand, parse_card, showdown_winner
from worlds.poker.evaluate import evaluate_hands
from worlds.poker.hands import HANDS, load_dataset
from worlds.poker.ingest import build_dataset, mask_frame
from worlds.poker.server import app


class PokerEvaluatorTest(unittest.TestCase):
    def test_evaluates_hand_categories_and_wheel_straight(self):
        royal, royal_name = evaluate_hand(("As", "Ks"), ("Qs", "Js", "Ts", "2d", "3c"))
        quads, quads_name = evaluate_hand(("Ah", "Ad"), ("Ac", "As", "Ks", "2d", "3c"))
        boat, boat_name = evaluate_hand(("9h", "9c"), ("Ks", "9d", "4s", "4c", "2h"))
        flush, flush_name = evaluate_hand(("As", "Jd"), ("Qs", "8s", "5d", "3s", "Ks"))
        wheel, wheel_name = evaluate_hand(("Ah", "2c"), ("3d", "4s", "5h", "Kc", "9d"))
        trips, _ = evaluate_hand(("7s", "7c"), ("Ts", "7d", "3c", "6h", "2d"))
        two_pair, _ = evaluate_hand(("Kh", "Qd"), ("Ks", "9d", "4s", "4c", "2h"))
        one_pair, _ = evaluate_hand(("Jc", "9c"), ("Jh", "8h", "3d", "5c", "2s"))
        high, _ = evaluate_hand(("Ah", "Th"), ("Jh", "8d", "3c", "5s", "2c"))

        ordered = [royal, quads, boat, flush, wheel, trips, two_pair, one_pair, high]
        self.assertEqual(ordered, sorted(ordered, reverse=True))
        self.assertEqual(royal_name, "Royal Flush")
        self.assertEqual(quads_name, "Four of a Kind, Aces")
        self.assertEqual(boat_name, "Full House, Nines full of Fours")
        self.assertEqual(flush_name, "Ace-high Flush")
        self.assertEqual(wheel_name, "Straight, Five-high")

    def test_rejects_invalid_and_duplicate_cards(self):
        with self.assertRaises(ValueError):
            parse_card("1s")
        with self.assertRaises(ValueError):
            showdown_winner(
                [("As", "Ks"), ("As", "Qd")], ("2c", "3d", "4h", "5s", "9c")
            )

    def test_every_builtin_hand_is_valid_and_balanced(self):
        self.assertEqual(len(HANDS), 12)
        winners = [h.winner for h in HANDS]
        self.assertEqual(winners.count(0), 6)
        self.assertEqual(winners.count(1), 6)
        for hand in HANDS:
            w, ranks = showdown_winner(
                [hand.players[0].hole_cards, hand.players[1].hole_cards], hand.board
            )
            self.assertEqual(w, hand.winner)
            self.assertEqual(tuple(ranks), hand.hand_ranks)


class PokerEnvTest(unittest.TestCase):
    def test_reset_hides_spoilers_and_step_grades_deterministically(self):
        env = gym.make("Whim/PokerShowdown-v0")
        obs, info = env.reset(seed=0, options={"hand": "triton-river-checkraise"})
        self.assertEqual(obs.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(obs.dtype, np.uint8)
        self.assertNotIn("winner", info)
        self.assertNotIn("hole_cards", info)
        self.assertEqual(len(info["players"]), 2)
        for player in info["players"]:
            self.assertNotIn("hole_cards", player)

        reveal, reward, terminated, truncated, verdict = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 1.0)
        self.assertTrue(verdict["success"])
        self.assertEqual(verdict["winner"], 0)
        self.assertEqual(verdict["hole_cards"], [["9h", "9c"], ["Kh", "Qd"]])
        self.assertFalse(np.array_equal(obs, reveal))

        # Wrong prediction scores 0.0
        env.reset(seed=0, options={"hand": "triton-river-checkraise"})
        _, wrong_reward, _, _, wrong_verdict = env.step(1)
        self.assertEqual(wrong_reward, 0.0)
        self.assertFalse(wrong_verdict["success"])
        self.assertEqual(wrong_verdict["winner"], 0)

    def test_rejects_invalid_actions_and_out_of_order_steps(self):
        env = PokerShowdown()
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=1)
        with self.assertRaises(ValueError):
            env.step(2)
        with self.assertRaises(ValueError):
            env.step(True)
        env.step(0)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_broadcast_masking_and_custom_dataset_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Draw a synthetic broadcast frame with bright green "RFID card" regions
            raw = Image.new("RGB", (640, 360), (20, 24, 30))
            draw = ImageDraw.Draw(raw)
            card_box_0 = (40, 240, 160, 330)
            card_box_1 = (480, 240, 600, 330)
            draw.rectangle(card_box_0, fill=(0, 255, 0))
            draw.rectangle(card_box_1, fill=(255, 0, 255))
            raw.save(root / "showdown.png")

            masked = mask_frame(raw, [card_box_0, card_box_1], mode="redact")
            # Confirm original neon card pixels are completely overwritten
            crop0 = np.asarray(masked.crop((45, 245, 155, 325)))
            self.assertLess(int(crop0[:, :, 1].max()), 200)

            manifest = {
                "hands": [
                    {
                        "id": "clip-01",
                        "title": "Stream Clip Hand",
                        "event": "Poker Stream",
                        "source_image": "showdown.png",
                        "reveal_image": "showdown.png",
                        "card_masks": [list(card_box_0), list(card_box_1)],
                        "players": [
                            {
                                "name": "Alice",
                                "position": "BTN",
                                "hole_cards": ["As", "Ad"],
                            },
                            {
                                "name": "Bob",
                                "position": "BB",
                                "hole_cards": ["Ks", "Kd"],
                            },
                        ],
                        "board": ["2c", "7d", "9h", "Js", "4c"],
                        "winner": 0,
                    }
                ]
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            out_dir = build_dataset(root / "manifest.json", root / "dataset")
            loaded = load_dataset(out_dir)
            self.assertEqual(len(loaded), 1)
            self.assertTrue(loaded[0].masked_image.exists())

            env = gym.make("Whim/PokerShowdown-v0", dataset=out_dir)
            obs, info = env.reset(seed=0)
            self.assertEqual(info["hand_id"], "clip-01")
            self.assertEqual(obs.shape, (HEIGHT, WIDTH, 3))
            reveal, reward, done, _, verdict = env.step(0)
            self.assertTrue(done)
            self.assertEqual(reward, 1.0)
            self.assertFalse(np.array_equal(obs, reveal))
            self.assertEqual(verdict["winner_name"], "Alice")

    def test_ingest_and_dataset_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = Image.new("RGB", (320, 180), (10, 10, 10))
            # Draw a distinctive bright blue bar at the very bottom edge (simulating bottom RFID cards)
            ImageDraw.Draw(img).rectangle((20, 160, 120, 180), fill=(0, 180, 255))
            img.save(root / "frame.png")

            # Reject empty or out-of-bounds card_masks
            with self.assertRaises(ValueError):
                mask_frame(img, [])
            with self.assertRaises(ValueError):
                mask_frame(img, [(400, 400, 500, 500)])

            # Reject path-traversal hand ID
            bad_id = {
                "hands": [
                    {
                        "id": "../../escape",
                        "source_image": "frame.png",
                        "card_masks": [[0, 0, 50, 50]],
                        "players": [{"name": "A"}, {"name": "B"}],
                        "winner": 0,
                    }
                ]
            }
            (root / "bad_id.json").write_text(json.dumps(bad_id))
            with self.assertRaises(ValueError):
                build_dataset(root / "bad_id.json", root / "out_bad_id")

            # Reject duplicate hand IDs in build_dataset
            dup = {
                "hands": [
                    {
                        "id": "same-id",
                        "source_image": "frame.png",
                        "card_masks": [[0, 0, 50, 50]],
                        "players": [{"name": "A"}, {"name": "B"}],
                        "winner": 0,
                    },
                    {
                        "id": "same-id",
                        "source_image": "frame.png",
                        "card_masks": [[0, 0, 50, 50]],
                        "players": [{"name": "A"}, {"name": "B"}],
                        "winner": 1,
                    },
                ]
            }
            (root / "dup.json").write_text(json.dumps(dup))
            with self.assertRaises(ValueError):
                build_dataset(root / "dup.json", root / "out_dup")

            # Reject invalid winner values in load_dataset
            for bad_winner in (-1, 2, True):
                ds = root / f"bad_winner_{bad_winner}"
                ds.mkdir()
                (ds / "hands.json").write_text(
                    json.dumps(
                        {
                            "hands": [
                                {
                                    "id": "h1",
                                    "players": [{"name": "A"}, {"name": "B"}],
                                    "winner": bad_winner,
                                }
                            ]
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    load_dataset(ds)

            # Bottom-edge revealed media pixels stay visible above the verdict banner
            good = {
                "hands": [
                    {
                        "id": "bottom-cards",
                        "source_image": "frame.png",
                        "reveal_image": "frame.png",
                        "card_masks": [[20, 160, 120, 180]],
                        "players": [{"name": "A"}, {"name": "B"}],
                        "winner": 0,
                    }
                ]
            }
            (root / "good.json").write_text(json.dumps(good))
            out_dir = build_dataset(root / "good.json", root / "out_good")
            env = PokerShowdown(dataset=out_dir)
            env.reset(seed=0)
            reveal, _, _, _, _ = env.step(0)
            # Viewport ends at HEIGHT - 42 = 498; bright blue bottom strip must survive inside viewport
            viewport = reveal[40 : HEIGHT - 42]
            self.assertGreater(int(viewport[:, :, 2].max()), 220)

    def test_offline_evaluator_runs_all_hands(self):
        runs = evaluate_hands(policy="player0", seed=0)
        self.assertEqual(len(runs), 12)
        self.assertEqual(sum(r["score"] for r in runs), 6)

    def test_web_player_api(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/worlds.css").status_code, 200)

        hands_res = client.get("/hands")
        self.assertEqual(hands_res.status_code, 200)
        hands = hands_res.json()
        self.assertEqual(len(hands), 12)
        self.assertNotIn("winner", hands[0])

        hand_id = hands[0]["id"]
        masked = client.post("/hand", json={"hand_id": hand_id, "guess": None})
        self.assertEqual(masked.status_code, 200)
        body = masked.json()
        self.assertFalse(body["revealed"])
        self.assertTrue(body["image"].startswith("data:image/png;base64,"))
        self.assertNotIn("winner", body)

        revealed = client.post("/hand", json={"hand_id": hand_id, "guess": 0})
        self.assertEqual(revealed.status_code, 200)
        rbody = revealed.json()
        self.assertTrue(rbody["revealed"])
        self.assertIn("winner", rbody)
        self.assertEqual(len(rbody["hole_cards"]), 2)

        missing = client.post("/hand", json={"hand_id": "nonexistent", "guess": None})
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
