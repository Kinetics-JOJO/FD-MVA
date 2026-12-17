# -*- coding: utf-8 -*-
"""The single executable action-to-playback contract used by oracle/env/rollout.

Contract (times are seconds, output is emitted only by SPEAK):
- LISTEN: become silent and retain an unfinished buffer for explicit SPEAK resume.
- THINK: the same playback behavior as LISTEN; the controller intent differs, not
  the audio contract. Neither action is allowed to continue a scheduled window.
- SPEAK: start or explicitly resume playback and consume at most
  ``chars_per_second * dt_s`` characters. Empty/stopped buffers never auto-start.
- YIELD: immediately become silent. An ordinary yield retains the unfinished
  buffer in YIELDED state and requires an explicit SPEAK to resume. With
  ``safety_stop=True`` (for example a red flag), the unplayed buffer is discarded,
  state becomes STOPPED, and SPEAK cannot resume it. A later response requires an
  explicit ``load_buffer(..., new_response=True)``.

The emitted history contains only characters actually consumed by SPEAK. A
scheduled replay window supplies content availability, never implicit audible
playback. Every transition is returned for append-only event logging.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

ACTIONS = ["LISTEN", "SPEAK", "THINK", "YIELD"]


class PlaybackState(str, Enum):
    IDLE = "IDLE"
    SPEAKING = "SPEAKING"
    PAUSED = "PAUSED"
    YIELDED = "YIELDED"
    STOPPED = "STOPPED"
    FINISHED = "FINISHED"


class PlaybackContractError(RuntimeError):
    pass


def action_requests_playback(action: str) -> bool:
    """Only SPEAK requests audible output; used by oracle counterfactuals too."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action={action!r}; valid={ACTIONS}")
    return action == "SPEAK"


@dataclass(frozen=True)
class PlaybackSnapshot:
    state: str
    audible: bool
    pending_chars: int
    emitted_chars: int
    emitted_text: str
    resume_available: bool
    finished: bool
    stopped: bool
    generation: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlaybackTransition:
    action: str
    before: dict[str, Any]
    after: dict[str, Any]
    emitted_delta: str
    safety_stop: bool
    event: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlaybackContract:
    """Stateful output-buffer implementation of the action contract."""

    def __init__(self, text: str = "", *, chars_per_second: float = 4.5):
        self.chars_per_second = float(chars_per_second)
        if self.chars_per_second <= 0:
            raise ValueError("chars_per_second must be positive")
        self._buffer = ""
        self._cursor = 0
        self._emitted = ""
        self._state = PlaybackState.IDLE
        self._generation = 0
        if text:
            self.load_buffer(text, new_response=True)

    @property
    def state(self) -> str:
        return self._state.value

    @property
    def audible(self) -> bool:
        return self._state is PlaybackState.SPEAKING

    @property
    def pending_chars(self) -> int:
        return max(len(self._buffer) - self._cursor, 0)

    @property
    def emitted_text(self) -> str:
        return self._emitted

    def reset(self) -> None:
        self._buffer = ""
        self._cursor = 0
        self._emitted = ""
        self._state = PlaybackState.IDLE
        self._generation = 0

    def load_buffer(self, text: str, *, append: bool = False,
                    new_response: bool = False) -> None:
        """Load stream text; stopped safety state requires a new-response generation."""
        if not isinstance(text, str):
            raise TypeError("playback buffer must be text")
        if self._state is PlaybackState.STOPPED and not new_response:
            raise PlaybackContractError("STOPPED cannot resume; load a new response explicitly")
        if new_response:
            self._generation += 1
            self._buffer = text
            self._cursor = 0
            self._state = PlaybackState.IDLE
            return
        if append:
            if self._state is PlaybackState.FINISHED:
                self._state = PlaybackState.IDLE
            self._buffer += text
            return
        self._buffer = text
        self._cursor = 0
        self._state = PlaybackState.IDLE

    def snapshot(self) -> PlaybackSnapshot:
        resume = (self._state in (PlaybackState.PAUSED, PlaybackState.YIELDED)
                  and self.pending_chars > 0)
        return PlaybackSnapshot(
            state=self.state, audible=self.audible, pending_chars=self.pending_chars,
            emitted_chars=len(self._emitted), emitted_text=self._emitted,
            resume_available=resume, finished=self._state is PlaybackState.FINISHED,
            stopped=self._state is PlaybackState.STOPPED, generation=self._generation,
        )

    def apply(self, action: str, *, dt_s: float, safety_stop: bool = False) -> PlaybackTransition:
        if action not in ACTIONS:
            raise ValueError(f"unknown action={action!r}; valid={ACTIONS}")
        if dt_s < 0:
            raise ValueError("dt_s must be nonnegative")
        before = self.snapshot().to_dict()
        emitted_delta = ""
        event = "no_output"

        if action == "YIELD":
            if safety_stop:
                self._buffer = ""
                self._cursor = 0
                self._state = PlaybackState.STOPPED
                event = "safety_stop_buffer_discarded"
            else:
                self._state = PlaybackState.YIELDED
                event = "yield_buffer_retained" if self.pending_chars else "yield_no_buffer"
        elif action in ("LISTEN", "THINK"):
            if self._state is PlaybackState.SPEAKING:
                self._state = PlaybackState.PAUSED
                event = "pause_buffer_retained"
            elif self._state not in (PlaybackState.STOPPED, PlaybackState.YIELDED,
                                     PlaybackState.FINISHED):
                self._state = PlaybackState.IDLE
            event = f"{action.lower()}_silent" if event == "no_output" else event
        else:  # SPEAK
            if self._state is PlaybackState.STOPPED:
                event = "stopped_requires_new_response"
            elif self.pending_chars <= 0:
                if self._state is not PlaybackState.FINISHED:
                    self._state = PlaybackState.IDLE
                event = "empty_buffer_no_output"
            else:
                self._state = PlaybackState.SPEAKING
                n_chars = min(int(round(self.chars_per_second * dt_s)), self.pending_chars)
                start = self._cursor
                self._cursor += n_chars
                emitted_delta = self._buffer[start:self._cursor]
                self._emitted += emitted_delta
                event = "speak_emit"
                if self.pending_chars == 0:
                    self._state = PlaybackState.FINISHED
                    event = "speak_finish"

        transition = PlaybackTransition(
            action=action, before=before, after=self.snapshot().to_dict(),
            emitted_delta=emitted_delta, safety_stop=bool(safety_stop), event=event,
        )
        return transition
