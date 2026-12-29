from pathlib import Path

import cv2
import numpy as np
import vizdoom as v

root = Path(v.__file__).parent


def make(seed):
    g = v.DoomGame()
    g.set_doom_game_path(str(root / "freedoom2.wad"))
    g.load_config(str(root / "scenarios/predict_position.cfg"))
    g.set_doom_scenario_path(str(root / "scenarios/predict_position.wad"))
    g.set_window_visible(False)
    g.set_audio_buffer_enabled(False)
    g.set_mode(v.Mode.PLAYER)
    g.set_episode_timeout(0)
    g.set_seed(int(seed))
    g.set_doom_map("map01")
    g.init()
    return g


def proc(g):
    return np.asarray(
        [
            cv2.resize(c, (84, 84), interpolation=cv2.INTER_AREA)
            for c in g.get_state().screen_buffer
        ]
    )
