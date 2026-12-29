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

"""Record no-input tracking features. See _sprite and _act_one."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from game import make, proc

COL = np.arange(84) - 41.5
seeds = (
    list(range(29000, 29256))
    + list(range(39000, 39256))
    + list(range(49000, 50024))
    + [25, 31, 22]
)


def extract(f):
    r, g, b = f[:, :, 6:14, :].astype(np.int16).transpose(1, 0, 2, 3)

    def conv(w):
        y = np.pad(w.clip(0).sum(axis=1), ((0, 0), (1, 1)))
        return y[:, :-2] + y[:, 1:-1] + y[:, 2:]

    mass = np.minimum(conv(b - g - 5), conv(r - g - 12))
    mass *= abs(COL - COL[mass.argmax(axis=1), None]) < 6
    x = (mass * COL).sum(1) / mass.sum(1).clip(1)
    x[mass.max(1) < 12] = np.nan
    area = np.zeros(len(x))
    bg = None
    for i in np.flatnonzero(~np.isnan(x)):
        near = abs(COL - x[i]) < 5.5
        scene = f[i].astype(np.int16)
        if bg is None:
            bg = scene.copy()
        bg[..., ~near] = scene[..., ~near]
        area[i] = (np.abs(scene - bg) > 14).any(axis=0).sum()
    return np.stack([x, area, mass.sum(1)])


def work(chunk):
    base = Path.cwd()
    with TemporaryDirectory(dir=base) as td, chdir(td):
        game = make(chunk[0])
        try:
            for s in chunk:
                p = base / "traces" / f"{s}.npy"
                if p.exists():
                    continue
                game.set_seed(s)
                game.new_episode()
                f = np.empty((525, 3, 17, 84), np.uint8)
                reward = 0.0
                for i in range(525):
                    f[i] = proc(game)[:, 34:51]
                    reward += game.make_action([0, 0, 0], 4)
                assert round(reward * 1000) == -2100 and not game.is_episode_finished()
                np.save(p, extract(f))
        finally:
            game.close()
