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

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    # Create dataset with default parameters
    print("Generating demo line dataset...")
    dataset = DemoLineDataset(
        n_episodes=50,  # Reduced for cleaner visualization
        n_steps=30,     # Reduced for cleaner visualization
        seed=42
    )
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Demo Line Dataset Visualization', fontsize=16, fontweight='bold')
    
    # Plot 1: All trajectories
    ax1 = axes[0, 0]
    
    for i in range(dataset.replay_buffer.n_episodes):
        episode = dataset.replay_buffer.get_episode(i)
        pos = episode['state']
        ax1.plot(pos[:, 0], pos[:, 1], alpha=0.6, linewidth=1.5)
        # Mark start and end points
        ax1.scatter(pos[0, 0], pos[0, 1], c='green', s=30, alpha=0.7, marker='o')
        ax1.scatter(pos[-1, 0], pos[-1, 1], c='red', s=30, alpha=0.7, marker='s')
    
    # Mark target region
    target_circle = patches.Circle((0, 1), 0.05, linewidth=2, edgecolor='red', 
                                 facecolor='none', linestyle='--', alpha=0.8)
    ax1.add_patch(target_circle)
    ax1.text(0.05, 1.05, 'Target (0,1)', fontsize=9, color='red')
    
    ax1.set_xlabel('X Position')
    ax1.set_ylabel('Y Position')
    ax1.set_title('All Trajectories\n(Green: Start, Red: End)')
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # Plot 2: Sample trajectories with control points
    ax2 = axes[0, 1]
    # Show first 5 trajectories with their Bezier control points
    generator = np.random.default_rng(seed=42)
    
    for i in range(min(5, dataset.replay_buffer.n_episodes)):
        episode = dataset.replay_buffer.get_episode(i)
        pos = episode['state']
        
        # Recreate control points (same logic as in dataset generation)
        start_pos = generator.uniform(low=-0.05, high=0.05, size=2)
        p0 = start_pos
        p3 = np.array([0, 1])
        p1 = generator.uniform(low=[-0.2, 0.2], high=[0.2, 0.5], size=2)
        p2 = generator.uniform(low=[-0.2, 0.5], high=[0.2, 0.8], size=2)
        
        # Plot trajectory
        ax2.plot(pos[:, 0], pos[:, 1], linewidth=2, alpha=0.8, label=f'Traj {i+1}')
        
        # Plot control points
        control_points = np.array([p0, p1, p2, p3])
        ax2.plot(control_points[:, 0], control_points[:, 1], 
                'o--', alpha=0.5, markersize=4)
    
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position')
    ax2.set_title('Sample Trajectories with Bezier Control Points')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    ax2.set_aspect('equal')
    
    # Plot 3: Action magnitudes distribution
    ax3 = axes[1, 0]
    all_actions = dataset.get_all_actions().numpy()
    action_magnitudes = np.linalg.norm(all_actions, axis=1)
    
    ax3.hist(action_magnitudes, bins=30, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Action Magnitude')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Action Magnitudes')
    ax3.grid(True, alpha=0.3)
    
    # Add statistics
    mean_mag = np.mean(action_magnitudes)
    std_mag = np.std(action_magnitudes)
    ax3.axvline(mean_mag, color='red', linestyle='--', 
               label=f'Mean: {mean_mag:.4f}')
    ax3.axvline(mean_mag + std_mag, color='orange', linestyle='--', alpha=0.7,
               label=f'Mean + Std: {mean_mag + std_mag:.4f}')
    ax3.legend()
    
    # Plot 4: Action vectors visualization
    ax4 = axes[1, 1]
    
    # Sample some trajectories and show action vectors
    for i in range(min(3, dataset.replay_buffer.n_episodes)):
        episode = dataset.replay_buffer.get_episode(i)
        pos = episode['state']
        actions = episode['action']
        
        # Plot trajectory
        ax4.plot(pos[:, 0], pos[:, 1], linewidth=2, alpha=0.6, 
                label=f'Trajectory {i+1}')
        
        # Plot action vectors (every 5th step for clarity)
        for j in range(0, len(actions), 5):
            ax4.arrow(pos[j, 0], pos[j, 1], 
                     actions[j, 0]*5, actions[j, 1]*5,  # Scale for visibility
                     head_width=0.01, head_length=0.01, 
                     fc='red', ec='red', alpha=0.6)
    
    ax4.set_xlabel('X Position')
    ax4.set_ylabel('Y Position')
    ax4.set_title('Sample Trajectories with Action Vectors\n(Arrows scaled 5x for visibility)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.set_aspect('equal')
    
    plt.tight_layout()
    
    # Print dataset statistics
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    print(f"Number of episodes: {dataset.replay_buffer.n_episodes}")
    print(f"Steps per episode: ~{dataset.replay_buffer.get_episode(0)['state'].shape[0]}")
    print(f"State dimension: {dataset.replay_buffer.get_episode(0)['state'].shape[1]}")
    print(f"Action dimension: {dataset.replay_buffer.get_episode(0)['action'].shape[1]}")
    print(f"Total samples: {len(dataset)}")
    
    # Action statistics
    all_actions = dataset.get_all_actions().numpy()
    print(f"\nAction Statistics:")
    print(f"  Mean magnitude: {np.mean(np.linalg.norm(all_actions, axis=1)):.4f}")
    print(f"  Std magnitude: {np.std(np.linalg.norm(all_actions, axis=1)):.4f}")
    print(f"  Max magnitude: {np.max(np.linalg.norm(all_actions, axis=1)):.4f}")
    
    # State statistics
    all_states = dataset.replay_buffer['state']
    print(f"\nState Statistics:")
    print(f"  X range: [{np.min(all_states[:, 0]):.3f}, {np.max(all_states[:, 0]):.3f}]")
    print(f"  Y range: [{np.min(all_states[:, 1]):.3f}, {np.max(all_states[:, 1]):.3f}]")
    
    # Show normalizer
    normalizer = dataset.get_normalizer()
    print(f"\nNormalizer fitted with 'limits' mode")
    print("="*50)
    
    plt.show()
    
    # Test sampling from dataset
    print("\nTesting dataset sampling...")
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Obs shape: {sample['obs'].shape}")
    print(f"Action shape: {sample['action'].shape}")
    print("Dataset ready for training!")