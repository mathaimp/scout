"""Gamepad input for the viewer (GLFW, no extra dependencies).

Layout (standard Xbox-style; PlayStation/8BitDo pads work through GLFW's
SDL gamepad mapping):

    left stick    forward/back = vx, left/right = vy
    right stick X turn rate wz (release it and heading hold re-latches)
    B / Circle    hold to stand (zeroes the command — the "e-stop")
    Start         reset the episode (and re-latch the heading)
    LB / RB       step the speed scale down / up (25% .. 100%)

Everything but the GLFW backend is pure and unit-tested with a fake pad.
"""

from dataclasses import dataclass

import numpy as np

SCALES = (0.25, 0.5, 0.75, 1.0)
STICK_DEADZONE = 0.12


@dataclass(frozen=True)
class PadState:
    """Standardized pad reading. Axes in [-1, 1], stick up = -1 (SDL)."""

    lx: float
    ly: float
    rx: float
    b: bool
    start: bool
    lb: bool
    rb: bool


@dataclass(frozen=True)
class PadInput:
    """Per-poll result: continuous sticks + edge-detected button events."""

    lx: float
    ly: float
    rx: float
    stand: bool  # B held
    reset: bool  # Start pressed this poll
    scale_step: int  # -1 (LB), +1 (RB), 0


def radial_deadzone(x: float, y: float, dz: float = STICK_DEADZONE):
    """Stick (x, y) -> same direction, magnitude rescaled so dz maps to 0."""
    m = float(np.hypot(x, y))
    if m < dz:
        return 0.0, 0.0
    k = min((m - dz) / (1.0 - dz), 1.0) / m
    return x * k, y * k


def axis_deadzone(x: float, dz: float = STICK_DEADZONE) -> float:
    if abs(x) < dz:
        return 0.0
    return float(np.sign(x)) * min((abs(x) - dz) / (1.0 - dz), 1.0)


def stick_command(lx, ly, rx, scale, vx_range, vy_range, wz_range) -> np.ndarray:
    """Stick positions -> [vx, vy, wz] (m/s, m/s, rad/s).

    Stick up (ly < 0) is forward; stick left (lx < 0) is a leftward step
    (+vy) and right-stick left is a left turn (+wz). A full push reaches
    scale x the policy's trained command limit; the asymmetric reverse
    limit (vx_range[0]) is respected. Exactly 0 inside the deadzone so
    heading hold sees "not steering".
    """
    x, y = radial_deadzone(lx, ly)
    f = -y  # forward fraction
    vx = f * (vx_range[1] if f >= 0.0 else -vx_range[0])
    vy = -x * vy_range[1]
    wz = -axis_deadzone(rx) * wz_range[1]
    return scale * np.array([vx, vy, wz], dtype=np.float32)


class Gamepad:
    """Polls a backend and turns raw state into PadInput (edges, hot-plug)."""

    def __init__(self, backend=None, verbose=True):
        self.backend = backend if backend is not None else GlfwBackend()
        self.verbose = verbose
        self._name = None
        self._prev = PadState(0, 0, 0, False, False, False, False)

    def poll(self):
        """-> PadInput, or None when no pad is connected."""
        reading = self.backend.read()
        if reading is None:
            if self._name is not None and self.verbose:
                print("gamepad disconnected — keyboard control", flush=True)
            self._name = None
            self._prev = PadState(0, 0, 0, False, False, False, False)
            return None
        name, s = reading
        if name != self._name and self.verbose:
            print(f"gamepad connected: {name}", flush=True)
        self._name = name
        p, self._prev = self._prev, s
        step = (1 if (s.rb and not p.rb) else 0) - (1 if (s.lb and not p.lb) else 0)
        return PadInput(s.lx, s.ly, s.rx, s.b, s.start and not p.start, step)


class GlfwBackend:
    """First connected GLFW joystick, normalized to PadState.

    Uses GLFW's gamepad mapping (standard layout) when the pad has one,
    otherwise falls back to the raw Linux xpad axis/button order. The raw
    fallback is a best guess — a pad without an SDL mapping may need it
    adjusted.
    """

    def __init__(self):
        self._glfw = None
        self._ok = False
        try:
            import glfw

            self._ok = bool(glfw.init())
            self._glfw = glfw
        except Exception as e:  # headless / no display
            print(f"gamepad unavailable (glfw: {e}) — keyboard control", flush=True)

    def read(self):
        if not self._ok:
            return None
        g = self._glfw
        g.poll_events()  # joystick hot-plug is detected in the event poll
        for jid in range(g.JOYSTICK_LAST + 1):
            if not g.joystick_present(jid):
                continue
            name = g.get_joystick_name(jid)
            name = name.decode() if isinstance(name, bytes) else str(name)
            if g.joystick_is_gamepad(jid):
                st = g.get_gamepad_state(jid)
                if st is None:
                    continue
                a, b = st.axes, st.buttons
                return name, PadState(
                    a[g.GAMEPAD_AXIS_LEFT_X],
                    a[g.GAMEPAD_AXIS_LEFT_Y],
                    a[g.GAMEPAD_AXIS_RIGHT_X],
                    bool(b[g.GAMEPAD_BUTTON_B]),
                    bool(b[g.GAMEPAD_BUTTON_START]),
                    bool(b[g.GAMEPAD_BUTTON_LEFT_BUMPER]),
                    bool(b[g.GAMEPAD_BUTTON_RIGHT_BUMPER]),
                )
            axes, btn = g.get_joystick_axes(jid), g.get_joystick_buttons(jid)
            if len(axes) < 4 or len(btn) < 8:
                continue  # not a gamepad-shaped device (mouse, keyboard, ...)
            return name + " (raw xpad order)", PadState(
                axes[0],
                axes[1],
                axes[3] if len(axes) >= 5 else axes[2],
                bool(btn[1]),
                bool(btn[7]),
                bool(btn[4]),
                bool(btn[5]),
            )
        return None
