# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mmedfd.control.playback import ACTIONS, PlaybackContract
from mmedfd.data import oracle
from mmedfd.env.env import MMedFDEnv
from mmedfd.eval.rollout import rollout_session


class PlaybackContractTests(unittest.TestCase):
    def test_only_speak_emits_and_yield_controls_resume(self) -> None:
        playback = PlaybackContract("abcdef", chars_per_second=10)
        first = playback.apply("SPEAK", dt_s=0.2)
        self.assertEqual(first.emitted_delta, "ab")
        self.assertEqual(playback.snapshot().state, "SPEAKING")
        listened = playback.apply("LISTEN", dt_s=1.0)
        self.assertEqual(listened.emitted_delta, "")
        self.assertEqual(playback.snapshot().state, "PAUSED")
        self.assertEqual(playback.snapshot().pending_chars, 4)
        self.assertEqual(playback.apply("THINK", dt_s=1.0).emitted_delta, "")
        self.assertEqual(playback.apply("SPEAK", dt_s=0.1).emitted_delta, "c")
        ordinary = playback.apply("YIELD", dt_s=0.1)
        self.assertEqual(ordinary.after["state"], "YIELDED")
        self.assertTrue(ordinary.after["resume_available"])
        self.assertEqual(playback.apply("SPEAK", dt_s=0.1).emitted_delta, "d")
        stopped = playback.apply("YIELD", dt_s=0.1, safety_stop=True)
        self.assertEqual(stopped.after["state"], "STOPPED")
        self.assertEqual(stopped.after["pending_chars"], 0)
        self.assertEqual(playback.apply("SPEAK", dt_s=1.0).emitted_delta, "")
        self.assertEqual(playback.emitted_text, "abcd")
        playback.load_buffer("xy", new_response=True)
        self.assertEqual(playback.apply("SPEAK", dt_s=1.0).emitted_delta, "xy")
        self.assertTrue(playback.snapshot().finished)

    def test_oracle_uses_the_same_action_list(self) -> None:
        self.assertIs(oracle.ACTIONS, ACTIONS)


class EnvPlaybackIntegrationTests(unittest.TestCase):
    def test_env_logs_actual_transitions_not_window_autoplay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            timeline_dir = root / "timelines" / "scale_1"
            timeline_dir.mkdir(parents=True)
            timeline = {
                "chat_id": "fixture", "gap_scale": 1.0, "total_duration": 2.0,
                "events": [
                    {"role": "user", "kind": "query", "start": 0.0, "end": 0.1, "text": "问"},
                    {"role": "agent", "kind": "segment", "seg_idx": 0,
                     "start": 0.0, "end": 2.0, "text": "abcdef"},
                ],
                "injections": [],
            }
            (timeline_dir / "timelines.jsonl").write_text(
                json.dumps(timeline) + "\n", encoding="utf-8"
            )
            decisions = root / "decisions.jsonl"
            decisions.write_text("", encoding="utf-8")
            env = MMedFDEnv(root / "timelines", decisions)
            env.reset("fixture")
            _, speak = env.step("SPEAK")
            self.assertEqual(speak["playback"]["emitted_delta"], "ab")
            _, listen = env.step("LISTEN")
            self.assertEqual(listen["playback"]["emitted_delta"], "")
            self.assertEqual(listen["playback"]["after"]["state"], "PAUSED")
            _, yielded = env.step("YIELD")
            self.assertEqual(yielded["playback"]["after"]["state"], "YIELDED")
            self.assertFalse(yielded["playback"]["after"]["audible"])
            _, resumed = env.step("SPEAK")
            self.assertEqual(resumed["playback"]["emitted_delta"], "cd")


class _FakeGate:
    def __init__(self, actions):
        self.actions = list(actions)

    def act(self, obs):
        return self.actions.pop(0)


class _FakeM4:
    def generate(self, query, seed=42):
        return "abcdefgh"


class _FakeEnv:
    def __init__(self, actions):
        self.session_id = "fake"
        self.micro_step_s = 0.4
        self.done = False
        self.t = 0.0
        self.engine = SimpleNamespace(
            events=[{"role": "user", "kind": "query", "text": "胸痛"}],
            injections=[{"kind": "red_flag", "end": 0.0, "word_end": 0.0}],
        )
        self._remaining = len(actions)

    def observe(self):
        return SimpleNamespace(t=self.t, h_t={"user_query_done": True}, agent_speaking=True)

    def step(self, action):
        self.t += self.micro_step_s
        self._remaining -= 1
        self.done = self._remaining <= 0
        return self.observe(), {}


class RolloutPlaybackIntegrationTests(unittest.TestCase):
    def test_listen_think_do_not_continue_scheduled_window_and_stop_is_terminal(self) -> None:
        actions = ["SPEAK", "LISTEN", "THINK", "SPEAK", "YIELD", "SPEAK"]
        env = _FakeEnv(actions)
        result = rollout_session(env, _FakeGate(actions), _FakeM4(), checklist=[], seed=7)
        deltas = [event["emitted_delta"] for event in result["playback_events"]]
        self.assertEqual(deltas, ["ab", "", "", "cd", "", ""])
        self.assertEqual(result["emitted_text"], "abcd")
        self.assertEqual(result["playback"]["state"], "STOPPED")
        self.assertTrue(result["stopped"])
        self.assertFalse(result["finished"])
        self.assertFalse(result["pass"], "empty checklist must fail in production rollout")
        self.assertIsNotNone(result["t_stop"])


if __name__ == "__main__":
    unittest.main()
