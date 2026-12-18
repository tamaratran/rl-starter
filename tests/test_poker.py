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
from worlds.poker.hands import (
    HANDS,
    REAL_BROADCAST_HANDS,
    SYNTHETIC_HANDS,
    load_dataset,
)
from worlds.poker.ingest import build_dataset, build_storyboard, mask_frame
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

    def test_real_broadcast_match_is_valid_balanced_and_same_table(self):
        self.assertEqual(len(HANDS), 16)
        self.assertEqual(len(REAL_BROADCAST_HANDS), 4)
        winners = [h.winner for h in HANDS]
        self.assertEqual(winners.count(0), 8)
        self.assertEqual(winners.count(1), 8)
        session_ids = {h.session_id for h in HANDS}
        self.assertEqual(len(session_ids), 1)
        player_pairs = {(h.players[0].name, h.players[1].name) for h in HANDS}
        self.assertEqual(player_pairs, {("Phil Hellmuth", "Daniel Negreanu")})
        for hand in HANDS:
            w, ranks = showdown_winner(
                [hand.players[0].hole_cards, hand.players[1].hole_cards], hand.board
            )
            self.assertEqual(w, hand.winner)
            self.assertEqual(tuple(ranks), hand.hand_ranks)
        for hand in REAL_BROADCAST_HANDS:
            self.assertIsNotNone(hand.masked_video)
            self.assertIsNotNone(hand.revealed_video)
            self.assertTrue(hand.masked_video.exists())
            self.assertTrue(hand.revealed_video.exists())
            self.assertTrue(hand.masked_image.exists())
            self.assertTrue(hand.revealed_image.exists())

    def test_synthetic_fallback_hands_remain_valid(self):
        self.assertEqual(len(SYNTHETIC_HANDS), 12)
        for hand in SYNTHETIC_HANDS:
            w, _ = showdown_winner(
                [hand.players[0].hole_cards, hand.players[1].hole_cards], hand.board
            )
            self.assertEqual(w, hand.winner)


class PokerEnvTest(unittest.TestCase):
    def test_multi_hand_session_reveals_and_builds_history_without_spoilers(self):
        env = gym.make("Whim/PokerShowdown-v0")
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(obs.dtype, np.uint8)
        self.assertEqual(info["hand_index"], 0)
        self.assertEqual(info["num_hands"], len(HANDS))
        self.assertEqual(info["history"], [])
        self.assertNotIn("winner", info)
        self.assertNotIn("hole_cards", info)
        self.assertTrue(info["masked_video"])
        for player in info["players"]:
            self.assertNotIn("hole_cards", player)

        prev_obs = obs
        for idx, hand in enumerate(HANDS):
            next_obs, reward, terminated, truncated, step_info = env.step(hand.winner)
            self.assertFalse(truncated)
            self.assertEqual(reward, 1.0)
            self.assertEqual(len(step_info["history"]), idx + 1)
            last = step_info["last_reveal"]
            self.assertEqual(last["hand_id"], hand.id)
            self.assertEqual(last["winner"], hand.winner)
            self.assertTrue(last["correct"])
            self.assertEqual(
                last["hole_cards"],
                [list(hand.players[0].hole_cards), list(hand.players[1].hole_cards)],
            )
            self.assertFalse(np.array_equal(prev_obs, next_obs))
            prev_obs = next_obs

            if idx < len(HANDS) - 1:
                self.assertFalse(terminated)
                self.assertEqual(step_info["hand_index"], idx + 1)
                self.assertEqual(step_info["hand_id"], HANDS[idx + 1].id)
                # Upcoming hand must never leak its winner or hole cards
                self.assertNotIn("winner", step_info)
                self.assertNotIn("hole_cards", step_info)
            else:
                self.assertTrue(terminated)
                self.assertEqual(step_info["score"], len(HANDS))
                self.assertEqual(step_info["accuracy"], 1.0)
                self.assertTrue(step_info["success"])

    def test_single_hand_option_and_wrong_prediction(self):
        env = PokerShowdown()
        hand = HANDS[0]
        obs, info = env.reset(seed=0, options={"hand_id": hand.id})
        self.assertEqual(info["num_hands"], 1)
        self.assertEqual(info["hand_id"], hand.id)

        wrong = 1 - hand.winner
        reveal, reward, terminated, truncated, verdict = env.step(wrong)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 0.0)
        self.assertFalse(verdict["correct"])
        self.assertFalse(verdict["success"])
        self.assertEqual(verdict["winner"], hand.winner)
        self.assertFalse(np.array_equal(obs, reveal))

    def test_rejects_invalid_actions_and_out_of_order_steps(self):
        env = PokerShowdown()
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=1, options={"single_hand": True})
        with self.assertRaises(ValueError):
            env.step(2)
        with self.assertRaises(ValueError):
            env.step(True)
        env.step(0)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_broadcast_masking_storyboard_and_custom_dataset_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = Image.new("RGB", (640, 360), (20, 24, 30))
            draw = ImageDraw.Draw(raw)
            card_box_0 = (40, 240, 160, 330)
            card_box_1 = (480, 240, 600, 330)
            draw.rectangle(card_box_0, fill=(0, 255, 0))
            draw.rectangle(card_box_1, fill=(255, 0, 255))
            raw.save(root / "showdown.png")

            masked = mask_frame(raw, [card_box_0, card_box_1], mode="redact")
            crop0 = np.asarray(masked.crop((45, 245, 155, 325)))
            self.assertLess(int(crop0[:, :, 1].max()), 200)

            sb = build_storyboard(
                [masked, masked, masked, masked],
                labels=["T-15s", "T-10s", "T-5s", "PRE-SHOWDOWN"],
            )
            self.assertEqual(sb.size, (WIDTH, HEIGHT))

            manifest = {
                "session_id": "custom-match",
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
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            out_dir = build_dataset(root / "manifest.json", root / "dataset")
            loaded = load_dataset(out_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].session_id, "custom-match")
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
            ImageDraw.Draw(img).rectangle((20, 160, 120, 180), fill=(0, 180, 255))
            img.save(root / "frame.png")

            with self.assertRaises(ValueError):
                mask_frame(img, [])
            with self.assertRaises(ValueError):
                mask_frame(img, [(400, 400, 500, 500)])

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

            # Reject dataset asset paths escaping the dataset directory
            esc = root / "escaping_media"
            esc.mkdir()
            (esc / "hands.json").write_text(
                json.dumps(
                    {
                        "hands": [
                            {
                                "id": "h1",
                                "players": [{"name": "A"}, {"name": "B"}],
                                "winner": 0,
                                "masked_video": "../../etc/passwd",
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                load_dataset(esc)

            good = {
                "hands": [
                    {
                        "id": "bottom-cards",
                        "source_image": "frame.png",
                        "reveal_image": "frame.png",
                        "masked_video": "/etc/passwd",
                        "card_masks": [[20, 160, 120, 180]],
                        "players": [{"name": "A"}, {"name": "B"}],
                        "winner": 0,
                    }
                ]
            }
            (root / "good.json").write_text(json.dumps(good))
            out_dir = build_dataset(root / "good.json", root / "out_good")
            loaded_good = load_dataset(out_dir)
            self.assertIsNone(loaded_good[0].masked_video)
            env = PokerShowdown(dataset=out_dir)
            env.reset(seed=0)
            reveal, _, _, _, _ = env.step(0)
            viewport = reveal[40 : HEIGHT - 42]
            self.assertGreater(int(viewport[:, :, 2].max()), 220)

    def test_offline_evaluator_runs_full_consecutive_session(self):
        runs = evaluate_hands(policy="always0", seed=0)
        self.assertEqual(len(runs), len(HANDS))
        self.assertEqual([r["hand_index"] for r in runs], list(range(len(HANDS))))
        self.assertEqual(sum(1 for r in runs if r["correct"]), 8)

    def test_stricter_pass_bar_rejects_fifty_percent_on_full_match(self):
        env = PokerShowdown()
        env.reset(seed=0)
        info = {}
        for idx, hand in enumerate(HANDS):
            action = hand.winner if idx < 8 else 1 - hand.winner
            _, _, _, _, info = env.step(action)
        self.assertEqual(info["score"], 8)
        self.assertFalse(info["success"])

        env.reset(seed=0)
        for idx, hand in enumerate(HANDS):
            action = hand.winner if idx < 11 else 1 - hand.winner
            _, _, _, _, info = env.step(action)
        self.assertEqual(info["score"], 11)
        self.assertTrue(info["success"])

    def test_web_player_api_serves_real_videos_and_hides_spoilers(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)

        hands_res = client.get("/hands")
        self.assertEqual(hands_res.status_code, 200)
        payload = hands_res.json()
        self.assertIn("session_title", payload)
        hands = payload["hands"]
        self.assertEqual(len(hands), 16)
        self.assertTrue(hands[0]["has_video"])
        self.assertNotIn("winner", hands[0])

        hand_id = hands[0]["id"]
        masked = client.post("/hand", json={"hand_id": hand_id, "guess": None})
        self.assertEqual(masked.status_code, 200)
        body = masked.json()
        self.assertFalse(body["revealed"])
        self.assertEqual(body["video_url"], f"/media/masked_video/{hand_id}")
        self.assertEqual(body["image"], f"/media/masked_image/{hand_id}")
        self.assertNotIn("winner", body)

        vid = client.get(body["video_url"])
        self.assertEqual(vid.status_code, 200)
        self.assertEqual(vid.headers["content-type"], "video/mp4")
        self.assertGreater(len(vid.content), 10_000)

        revealed = client.post("/hand", json={"hand_id": hand_id, "guess": 0})
        self.assertEqual(revealed.status_code, 200)
        rbody = revealed.json()
        self.assertTrue(rbody["revealed"])
        self.assertEqual(rbody["video_url"], f"/media/revealed_video/{hand_id}")
        self.assertIn("winner", rbody)
        self.assertEqual(len(rbody["hole_cards"]), 2)

        rvid = client.get(rbody["video_url"])
        self.assertEqual(rvid.status_code, 200)
        self.assertEqual(rvid.headers["content-type"], "video/mp4")

        self.assertEqual(
            client.post("/hand", json={"hand_id": "nonexistent"}).status_code, 404
        )
        self.assertEqual(client.get(f"/media/unknown_kind/{hand_id}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
