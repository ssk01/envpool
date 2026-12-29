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

"""Real ViZDoom rollouts, memoized by seed and actual action sequence."""

import json
import math
import multiprocessing as mp
import os
import tempfile
from multiprocessing.util import Finalize
from pathlib import Path

from game import make, np, proc, v

COL = np.arange(84) - 41.5
YAW = np.cumsum([7.03125, 12.3046875, 14.0625])
N = [0, 0, 0]


def sprite(o):
    r, g, b = o[:, 40:48].astype(np.int16)
    mass = np.minimum(
        np.convolve((b - g - 5).clip(0).sum(axis=0), (1, 1, 1), "same"),
        np.convolve((r - g - 12).clip(0).sum(axis=0), (1, 1, 1), "same"),
    )
    if mass.max() < 12:
        return None
    mass = mass * (abs(COL - COL[mass.argmax()]) < 6)
    return float(mass @ COL / mass.sum())


def cleanup():
    gun.close()
    os.chdir(td.name + "/..")
    td.cleanup()


def init():
    global gun, td
    td = tempfile.TemporaryDirectory(dir=Path.cwd())
    os.chdir(td.name)
    gun = make(25)
    Finalize(None, cleanup, exitpriority=10)


def play(job):
    s, c, k, turn = job
    side = 1 if k > 0 else -1
    n = abs(k)
    gun.set_seed(int(s))
    gun.new_episode()
    score = 0.0
    if c:
        score += gun.make_action(N, 4 * int(c))
    obs = []
    t = c
    for i in range(n):
        if t >= 525:
            break
        score += gun.make_action([int(side < 0), int(side > 0), int(i == n - 2)], 4)
        t += 1
        if gun.is_episode_finished():
            break
        if turn == 2:
            x = sprite(proc(gun))
            obs.append(
                None
                if x is None
                else 42 * math.tan(math.radians(side * YAW[i]) + math.atan(x / 42))
            )
    if turn == 2:
        return tuple(obs)
    if t < 525 and not gun.is_episode_finished():
        score += gun.make_action([int(turn * side < 0), int(turn * side > 0), 0], 4)
        t += 1
    while t < 525 and not gun.is_episode_finished():
        score += gun.make_action(N, 4)
        t += 1
    return (
        int(gun.get_game_variable(v.GameVariable.KILLCOUNT)),
        round(score * 1000),
        int(t),
        int(gun.get_game_variable(v.GameVariable.DAMAGECOUNT)),
    )


class Bank:
    def __init__(self, n=8):
        self.path = Path("rollouts.json")
        self.cache = (
            {tuple(k): tuple(v) for k, v in json.loads(self.path.read_text())}
            if self.path.exists()
            else {}
        )
        self.pool = mp.Pool(n, initializer=init)

    def fetch(self, keys):
        need = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if need:
            results = self.pool.map(play, need, chunksize=min(16, 1 + len(need) // 64))
            self.cache.update(zip(need, results, strict=True))
        return len(need)

    def dump(self):
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(list(self.cache.items())))
        temp.replace(self.path)

    def done(self):
        self.pool.close()
        self.pool.join()
        self.dump()
