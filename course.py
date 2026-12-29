# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from EnvPool's PredictPosition player for batch replay of saved candidates.

"""Vectorized evaluation of candidate motion/aim rules with actual terminal results."""

import hashlib
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from openings import seeds
from simulate import YAW

S = np.array(seeds)
B = len(seeds) - 3
base = {
    "flight": 9.15,
    "slow": 1.58,
    "drift": 0.15,
    "shrink": 2.25,
    "near": -1.5,
    "far": 12.5,
    "patience": 315,
    "gate": 3.7,
    "low": 1.51,
    "high": 1.69,
    "left": -4.3,
    "right": -1.9,
    "stable": 0.18,
    "small": 24,
    "loss": 2.5,
    "both": False,
    "blend": 0.5,
    "bound": 1.7,
    "close": 30,
    "tiny": 24,
    "long": 15,
    "minimum": 1.65,
    "edge": 3.1,
    "soft": 1.55,
    "medium": 25,
    "bias2": 0.0,
    "bias3": 0.0,
    "mode": 0,
    "tau": 7.25,
    "exponent": 0.5,
    "area_ref": 26.0,
    "slope": 0.0,
    "extra": 0.0,
    "fast": False,
    "grow": 100,
    "max_size": 200,
    "early_until": 525,
    "early_size": 0,
    "fade": 1.0,
    "slip": 99,
    "slow_drop": 0.0,
    "extra_turn": 0,
    "asym": 0.0,
    "early_min": 0.0,
    "center3": 0.0,
    "floor": 0.0,
    "cap": 1.0,
    "drop": 100.0,
    "sway": 100.0,
    "min_v": 0.0,
    "turn3": 0.0,
    "kick": 0.0,
    "boost": 0.0,
    "edge3": 0.0,
}


def lead(x, v, f):
    return x + (2 + (f - 2) * np.hypot(1.0, (x + f * v) / 42)) * v


class Course:
    def __init__(self, bank):
        self.bank = bank
        self.track = np.stack([np.load(f"traces/{s}.npy") for s in seeds])
        x, a, _m = self.track.transpose(1, 0, 2)
        self.x = x
        z = sliding_window_view(
            np.pad(x, ((0, 0), (1, 0)), constant_values=np.nan), 9, axis=1
        )
        aa = sliding_window_view(a, 6, axis=1)[:, 2:]
        full = ~np.isnan(z[:, :, 0])
        last = z[:, :, -3:].mean(-1)
        speed = np.where(
            full, (last - z[:, :, :3].mean(-1)) / 6, (last - z[:, :, 1:4].mean(-1)) / 5
        )
        stride = np.abs(speed)
        now = last + speed
        side = np.where(speed > 0, 1, -1)
        pos = now * side
        change = np.abs(speed - (z[:, :, -1] - z[:, :, -4]) / 3)
        size = aa[:, :, -3:].mean(-1)
        loss = aa[:, :, :3].mean(-1) - size
        valid = ~np.isnan(z[:, :, 1:]).any(axis=-1)
        # Superset of all grid windows (including loss/drift relaxation).
        late = np.clip((np.arange(7, 525) - 180) / 280, 0, 1)
        valid &= (
            (stride >= 1.34 - 0.84 * late)
            & (change <= 0.45 + 0.6 * late)
            & ((loss <= 8 + 6 * late) | (np.arange(7, 525) < 10))
            & (pos > -10 - 8 * late)
            & (pos < 19 + 9 * late)
        )
        i, j = np.where(valid)
        self.i = i
        self.step = j + 7
        self.v = stride[i, j]
        self.pos = pos[i, j]
        self.side = side[i, j]
        self.change = change[i, j]
        self.size = size[i, j]
        self.loss = loss[i, j]
        self.full = full[i, j]
        self.detail = {}
        print("windows", len(i), flush=True)

    @lru_cache(maxsize=4)  # noqa: B019
    def angles(self, f):
        def angle(n):
            return np.abs(
                np.degrees(np.arctan(lead(self.pos + (n - 2) * self.v, self.v, f) / 42))
                - YAW[n - 1]
            )

        return angle(2), angle(3)

    def select(self, p):
        late = np.clip((self.step - p.patience) / (460 - p.patience), 0, 1)
        early = (
            ((self.side == 1) | p.both)
            & (self.v > p.low)
            & (self.v < p.high)
            & (self.pos > p.left)
            & (self.pos < p.right)
            & (self.change < p.stable)
            & (self.size < p.small)
            & ((self.step < 10) | (self.loss <= p.loss))
        )
        early &= (
            (self.step <= p.early_until)
            & (self.size >= p.early_size)
            & ((self.step < 10) | (self.v >= p.early_min))
        )
        late = np.minimum(late * p.fade, p.cap)
        normal = (
            self.full
            & (self.v >= p.slow - 0.84 * late)
            & (self.change <= p.drift + 0.6 * late)
            & (self.loss <= p.shrink + 6 * late)
            & (self.pos > p.near - 8 * late)
            & (self.pos < p.far + 9 * late)
        )
        normal &= (self.loss >= -p.grow) & (self.size <= p.max_size)
        normal &= (self.change <= p.sway) & (self.loss <= p.drop) & (self.v >= p.min_v)
        if p.floor:
            early &= self.size >= p.floor
            normal &= self.size >= p.floor
        a, b = self.angles(p.flight)
        two = normal & (a < p.gate + late)
        three = normal & (b < p.gate + late)
        take = np.flatnonzero(early | two | three)
        q = take[np.r_[True, self.i[take][1:] != self.i[take][:-1]]]
        n = np.where(~two[q] & three[q], 3, 2)
        return q, n

    def launch(self, q, n):
        i = self.i[q]
        keys = list(
            zip(S[i].tolist(), self.step[q].tolist(), (n * self.side[q]).tolist())
        )
        todo = [(j, key) for j, key in enumerate(keys) if key not in self.detail]
        ne = self.bank.fetch([(*k, 2) for _, k in todo])
        for j, key in todo:
            _s, c, k = key
            sign = 1 if k > 0 else -1
            r = self.x[i[j], c]
            pts = [self.x[i[j], c - 1], r]
            for x in self.bank.cache[(*key, 2)]:
                pts.append(pts[-1] + self.v[q[j]] * sign if x is None else x)
            if len(pts) < abs(k) + 2:
                pts.extend([pts[-1]] * (abs(k) + 2 - len(pts)))
            self.detail[key] = (
                (sum(pts[-3:]) / 3) * sign,
                (pts[-1] - pts[-4]) / 3 * sign,
            )
        u, w = np.asarray([self.detail[k] for k in keys]).T
        return keys, u, w, ne

    def aim(self, q, n, p, u, w):
        v = self.v[q]
        size = self.size[q]
        reach = u + v
        speed = v + p.blend * (w - v)
        angle = (
            np.degrees(np.arctan(lead((u + speed) - 2 * speed, speed, p.flight) / 42))
            - YAW[n - 1]
        )
        angle += np.where(n == 2, p.bias2, p.bias3)
        turn = np.where(angle > YAW[0] / 4, 1, np.where(angle < -YAW[0] / 4, -1, 0))
        if p.fast:
            turn = np.where((v > p.bound) & (n == 2), 1, turn)
        small = v <= p.bound
        turn = np.select(
            [
                small & (n == 3) & (size < p.tiny),
                small & (n == 3) & (size > p.close),
                small & (n == 2) & (reach < p.minimum),
                small & (n == 2) & (reach > p.edge) & (v < p.soft),
                small & (n == 2) & (size < p.medium) & (reach <= p.edge),
            ],
            [np.where(reach >= p.long, 1, 0), -1, -1, 1, 0],
            turn,
        )
        turn = np.where((n == 2) & (v - w > p.slip) & (reach <= p.edge), -1, turn)
        turn = np.where(
            (n == 2)
            & (reach > p.edge)
            & (size < p.extra_turn)
            & (reach <= 5)
            & (v <= p.bound),
            1,
            turn,
        )
        turn = np.where((n == 2) & (size < p.kick) & (reach <= p.edge), -1, turn)
        if p.mode:
            tau = np.clip(
                p.tau * (p.area_ref / np.maximum(1, size)) ** p.exponent, 6.1, 8.6
            )
            theta = np.arctan2(reach, 42) + np.arcsin(
                np.clip((tau * speed) / np.hypot(42, reach), -1, 1)
            )
            delta = np.degrees(theta) - YAW[n - 1] + np.where(n == 2, p.bias2, p.bias3)
            delta += p.asym * self.side[q] + p.center3 * (v - w)
            alternative = np.where(
                delta > YAW[0] / 4, 1, np.where(delta < -YAW[0] / 4, -1, 0)
            )
            alternative = np.where(
                (reach >= p.turn3) & (p.turn3 != 0) & (size <= p.edge3), 1, alternative
            )
            use = (n == p.mode) if p.mode in (2, 3) else np.ones(len(q), bool)
            turn = np.where(use, alternative, turn)
        return turn

    def run(self, params):
        p = SimpleNamespace(**params)
        q, n = self.select(p)
        keys, u, w, ne = self.launch(q, n)
        turns = self.aim(q, n, p, u, w)
        paths = [(*k, t) for k, t in zip(keys, turns.tolist(), strict=True)]
        sig = hashlib.sha256(
            np.array([k for k in paths if k[0] >= 29000], dtype="<i4").tobytes()
        ).hexdigest()
        nc = self.bank.fetch(paths)
        results = np.tile(np.array([0, -2100, 525, 0]), (len(seeds), 1))
        results[self.i[q]] = np.array([self.bank.cache[k] for k in paths])
        kill, score, t, _damage = results.T
        public = int(kill[:256].sum())
        valid = (
            public >= 249
            and kill[-3:].all()
            and max(t[-3:-1]) <= 75
            and t[-3:].sum() <= 562
            and max(t[[16, 99]]) <= 30
        )
        value = (int(kill[:B].sum()), int(score[:B].sum()))
        return {
            "sig": sig,
            "valid": bool(valid),
            "value": value,
            "segments": [int(z.sum()) for z in np.split(kill[:B], [256, 512])],
            "reg": t[-3:].tolist(),
            "nc": nc,
            "ne": ne,
            "paths": paths,
            "results": results,
            "q": q,
            "n": n,
            "turn": turns,
            "u": u,
            "w": w,
        }
