import argparse
import pathlib
import torch
import dill
import hydra
import matplotlib.pyplot as plt
from matplotlib import animation

from diffusion_policy.env.demo_line.demo_line_env import DemoLineEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper


def load_policy(ckpt_path: str, device: str = 'cpu'):
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill, map_location=device)
    cfg = payload['cfg']
    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace = workspace_cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.eval().to(device)
    return policy, cfg


def rollout(policy, cfg, n_steps, device='cpu', action_scale=1.0):
    env = MultiStepWrapper(
        DemoLineEnv(),
        n_obs_steps=cfg.n_obs_steps,
        n_action_steps=cfg.n_action_steps,
        max_episode_steps=n_steps
    )

    obs = env.reset()  # (To, Do)
    trajectory = [obs[-1].copy()]  # record most recent state

    for _ in range(n_steps):
        obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            action_dict = policy.predict_action({'obs': obs_tensor})
        action = action_dict['action'][0].cpu().numpy()  # (Ta, Da)
        # scale the magnitude of each primitive action
        action *= action_scale
        obs, reward, done, info = env.step(action)
        trajectory.append(obs[-1].copy())
        if done:
            break
    return torch.tensor(trajectory).numpy()


def animate(traj):
    fig, ax = plt.subplots(figsize=(4, 6))
    ax.set(xlim=(-0.4, 0.4), ylim=(-0.1, 1.1), aspect='equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('DemoLine Policy Rollout')

    # goal point at (0,1)
    ax.scatter([0], [1], c='red', label='goal (0,1)')

    line, = ax.plot([], [], 'bo-', lw=2)

    def init():
        line.set_data([], [])
        return (line,)

    def update(frame_idx):
        line.set_data(traj[:frame_idx + 1, 0], traj[:frame_idx + 1, 1])
        return (line,)

    ani = animation.FuncAnimation(
        fig, update, frames=len(traj), init_func=init, interval=80, blit=True)

    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize a DemoLine policy rollout.')
    parser.add_argument('--checkpoint', '-c', required=True,
                        help='Path to model checkpoint (.ckpt) to load.')
    parser.add_argument('--device', '-d', default='cpu',
                        help='Torch device to run the policy on.')
    parser.add_argument('--scale', '-s', type=float, default=1.0,
                        help='Scale factor applied to each action (e.g. 0.3 for shorter steps).')
    parser.add_argument('--steps', '-n', type=int, default=None,
                        help='Number of simulation steps to visualize (default: value from config).')
    args = parser.parse_args()

    ckpt_path = pathlib.Path(args.checkpoint).expanduser()
    assert ckpt_path.exists(), f'Checkpoint not found: {ckpt_path}'

    policy, cfg = load_policy(str(ckpt_path), device=args.device)
    n_steps = args.steps if args.steps is not None else cfg.task.env_runner.max_steps
    traj = rollout(policy, cfg, n_steps=n_steps, device=args.device, action_scale=args.scale)
    animate(traj) 