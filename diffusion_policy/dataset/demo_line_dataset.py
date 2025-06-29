from typing import Dict
import torch
import numpy as np
import copy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset

class DemoLineDataset(BaseLowdimDataset):
    def __init__(self,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            n_episodes=100,
            n_steps=50
            ):
        
        super().__init__()
        
        replay_buffer = ReplayBuffer.create_empty_numpy()
        generator = np.random.default_rng(seed=seed)

        for i in range(n_episodes):
            start_pos = generator.uniform(low=-0.05, high=0.05, size=2)
            
            # generate a noisy trajectory from start_pos to (0,1)
            # using cubic Bezier curve
            # with control points p0, p1, p2, p3
            p0 = start_pos
            p3 = np.array([0,1])
            p1 = generator.uniform(low=[-0.2, 0.2], high=[0.2, 0.5], size=2)
            p2 = generator.uniform(low=[-0.2, 0.5], high=[0.2, 0.8], size=2)
            
            ts = np.linspace(0,1,n_steps)
            
            # (1-t)^3 p0 + 3(1-t)^2 t p1 + 3(1-t) t^2 p2 + t^3 p3
            pos = np.power(1-ts,3).reshape(-1,1) * p0.reshape(1,2) \
                + 3 * np.power(1-ts,2).reshape(-1,1) * ts.reshape(-1,1) * p1.reshape(1,2) \
                + 3 * (1-ts).reshape(-1,1) * np.power(ts,2).reshape(-1,1) * p2.reshape(1,2) \
                + np.power(ts,3).reshape(-1,1) * p3.reshape(1,2)
            pos += generator.normal(scale=0.01, size=pos.shape)
            pos = pos.astype(np.float32)

            # now compute actions
            action = np.diff(pos, axis=0)

            episode = {
                'state': pos[:-1], # T, 2
                'action': action, # T, 2
            }
            replay_buffer.add_episode(episode)
        
        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask)
        
        self.replay_buffer = replay_buffer
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = {
            'obs': self.replay_buffer['state'],
            'action': self.replay_buffer['action']
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        data = {
            'obs': sample['state'].astype(np.float32), # T, Do
            'action': sample['action'].astype(np.float32) # T, Da
        }
        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data 