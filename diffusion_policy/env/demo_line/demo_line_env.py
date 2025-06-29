import gym
import numpy as np
from gym.spaces import Box

class DemoLineEnv(gym.Env):
    def __init__(self, render_size=None):
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        self.action_space = Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        self.pos = None
        self.render_size = render_size # not used

    def reset(self):
        self.pos = np.random.uniform(low=-0.05, high=0.05, size=2).astype(np.float32)
        return self.pos

    def step(self, action):
        self.pos += action
        reward = -np.linalg.norm(self.pos - np.array([0,1], dtype=np.float32))
        done = False
        info = {}
        return self.pos, reward, done, info

    def render(self, mode='rgb_array'):
        # not implemented
        return np.zeros((1,1,3), dtype=np.uint8)

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed) 