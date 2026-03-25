import os
import os.path as osp
import csv
import numpy as np
import torch
import pdb
import pybullet as p
import argparse
import math
import time
from types import MethodType

from diffusion.denoising_diffusion_pytorch_pnwp import GaussianDiffusion  # TODO
from denoising_diffusion_pytorch import Trainer
from denoising_diffusion_pytorch.datasets.tamp import KukaDataset
from denoising_diffusion_pytorch.mixer import MixerUnet
from denoising_diffusion_pytorch.temporal_attention import TemporalUnet
from denoising_diffusion_pytorch.utils.rendering import KukaRenderer
import diffusion.utils as utils
# import environments
from imageio import get_writer
import torch.nn as nn

from diffusion.models.mlp import TimeConditionedMLP
from diffusion.models import Config
from diffusion.tree.tree import TrajAggTree

from gym_stacking.utils import get_bodies, sample_placement, pairwise_collision, \
    RED, GREEN, BLUE, BLACK, WHITE, BROWN, TAN, GREY, connect, get_movable_joints, set_joint_position, set_pose, add_fixed_constraint, remove_fixed_constraint, set_velocity, get_joint_positions, get_pose, enable_gravity, WorldSaver

from gym_stacking.pick_env_pnwp import PickandPutEnv, get_env_state
import gym_stacking.pick_env_pnwp as pick_env_pnwp_module
from tqdm import tqdm


DTYPE = torch.float
DEVICE = 'cuda:0'


import numpy as np
from collections import deque

def counterclockwise_score_rotation_invariant(points, correct_order):
    """
    Compute rotation-invariant likelihood score for counterclockwise ordering.
    
    Parameters:
    points (dict): Dictionary of point names and their (x, y) coordinates.
    correct_order (list): Expected counterclockwise order.
    
    Returns:
    int: Maximum likelihood score (0 to 4).
    """
    # Compute angles
    angles = {name: np.arctan2(y, x) for name, (x, y) in points.items()}
    
    # Sort points by angle
    sorted_points = sorted(angles, key=angles.get)

    # Try all cyclic shifts to match correct order
    max_score = 0
    sorted_deque = deque(sorted_points)
    
    for _ in range(len(sorted_points)):  
        # Count correctly positioned points
        score = sum(1 for i in range(4) if sorted_deque[i] == correct_order[i])
        max_score = max(max_score, score)
        
        # Rotate the list
        sorted_deque.rotate(-1)
    
    return max_score, sorted_points

# Example points on unit circle
points = {
    "A": (0.866, 0.5),
    "B": (0, 1),
    "C": (-0.866, 0.5),
    "D": (-1, 0)
}

# Correct counterclockwise order
correct_order = ["A", "B", "C", "D"]

# Compute rotation-invariant score
score, sorted_order = counterclockwise_score_rotation_invariant(points, correct_order)
# Output results
print(f"Sorted order: {' -> '.join(sorted_order)}")
print(f"Max rotation-invariant likelihood score: {score}")

def to_torch(x, dtype=None, device=None):
	dtype = dtype or DTYPE
	device = device or DEVICE
	if type(x) is dict:
		return {k: to_torch(v, dtype, device) for k, v in x.items()}
	elif torch.is_tensor(x):
		return x.to(device).type(dtype)
		# import pdb; pdb.set_trace()
	return torch.tensor(x, dtype=dtype, device=device)

def execute(samples, env, render_dim=[1024, 1024], idx=0):
    # postprocess_samples = []

    states = [get_env_state(env.robot, env.cubes, env.attachments)]
    rewards = 0
    ims = []
    near = 0.001
    far = 4.0
    projectionMatrix = p.computeProjectionMatrixFOV(60., 1.0, near, far)

    location = np.array([0.8, 1.5, 2.4])
    end = np.array([0.0, 0.0, 0.0])
    viewMatrix = p.computeViewMatrix(location, end, [0, 0, 1])
    joints = get_movable_joints(env.robot)
    gains = np.ones(len(joints))


    dists = []
    for ind, sample in enumerate(samples[1:]):
        p.setJointMotorControlArray(bodyIndex=env.robot, jointIndices=joints, controlMode=p.POSITION_CONTROL,
                targetPositions=sample[:7], positionGains=gains)

        joint_pos = sample[:7]
        contact = [sample[14+j*8] for j in range(4)]
        action = np.concatenate([joint_pos, contact], dtype=np.float32)

        state, reward, done, _ = env.step(action)

        if env.save_render:
            _, _, im, _, seg = p.getCameraImage(width=render_dim[0], height=render_dim[1], viewMatrix=viewMatrix, projectionMatrix=projectionMatrix)
            im = np.array(im)
            im = im.reshape((render_dim[0], render_dim[1], 4))[:, :, :3]
            # writer.append_data(im)
            ims.append(im)

        states.append(get_env_state(env.robot, env.cubes, env.attachments))

        if ind < samples.shape[0] - 2:
            actual_state = states[-1]
            pred_state = samples[ind+2]
            vec1 = np.concatenate([actual_state[:7], [actual_state[14+j*8] for j in range(4)]], dtype=np.float32)
            vec2 = np.concatenate([pred_state[:7], [pred_state[14+j*8] for j in range(4)]], dtype=np.float32)
            dist = np.linalg.norm(vec1 - vec2)
            dists.append(dist)

        rewards = rewards + reward

    env.attachments[:] = 0
    env.get_state()  # env.get_state is also set_state
    reward = env.compute_reward()
    rewards = rewards + reward
    state = get_env_state(env.robot, env.cubes, env.attachments)

    # writer.close()

    if np.max(dists) > 1.02:
        print("BAD?")
        # rewards = 0.   # TODO: delete bad trajectory in this way

    return state, states, ims, rewards


def _snapshot_env(env):
    return {
        "attachments": env.attachments.copy(),
        "stack_map": env.stack_map.copy(),
        "progress": int(env.progress),
        "step_counter": int(env.step_counter),
    }


def _restore_env(env, snap):
    env.attachments = snap["attachments"].copy()
    env.stack_map = snap["stack_map"].copy()
    env.progress = int(snap["progress"])
    env.step_counter = int(snap["step_counter"])
    env.get_state()


def _override_env_step_sim_steps(env, sim_steps):
    sim_steps = int(sim_steps)
    if sim_steps <= 0:
        raise ValueError(f"sim_steps must be >= 1, got {sim_steps}")

    def _step(self, action):
        joint_pos = action[:7]
        self.attachments = action[7:11]

        self.update_joint_pos(joint_pos)
        self.attach_link()

        for _ in range(sim_steps):
            p.stepSimulation()
            pick_env_pnwp_module.time.sleep(1.0 / 240.0)

        done = self.step_counter > self.max_length

        self.state = self.get_state()
        reward = self.compute_reward()

        self.step_counter = self.step_counter + 1

        return np.array(self.state, dtype=np.float32), reward, done, {}

    env.step = MethodType(_step, env)


def _snis_from_rewards(rewards_np, beta=1.0, max_log_h=None):
    # f(tau)=R(tau), h(tau)=exp(beta * R(tau))
    log_h = beta * rewards_np
    if max_log_h is not None:
        log_h = np.minimum(log_h, max_log_h)

    m = np.max(log_h)
    h = np.exp(log_h - m)
    w = h / (np.sum(h) + 1e-12)

    e_p = float(np.mean(rewards_np))
    e_tilt = float(np.sum(w * rewards_np))
    log_z = float(m + np.log(np.mean(np.exp(log_h - m))))
    ess = float(1.0 / (np.sum(w ** 2) + 1e-12))
    return e_p, e_tilt, log_z, ess, w


def eval_tilted_episode(env, dataset, trainer, batch_size, beta=1.0, max_log_h=None, seed=None):
    state = env.reset(seed=seed)
    obs_dim = dataset.obs_dim

    state_np = np.asarray(state, dtype=np.float32)
    if state_np.shape[-1] == obs_dim + 4:
        state_obs = state_np[..., :-4]
    elif state_np.shape[-1] == obs_dim:
        state_obs = state_np
    else:
        raise ValueError(f"Unexpected state dim {state_np.shape[-1]} (expected {obs_dim} or {obs_dim + 4})")

    obs = torch.tensor(state_obs, dtype=torch.float32, device='cuda')
    mins = torch.as_tensor(dataset.mins, dtype=obs.dtype, device=obs.device)
    maxs = torch.as_tensor(dataset.maxs, dtype=obs.dtype, device=obs.device)
    obs = (obs - mins) / (maxs - mins + 1e-8)
    obs = (obs - 0.5) * 2
    obs = obs[None, None, None]
    conditions = [(0, obs_dim, obs)]

    with torch.no_grad():
        samples = trainer.ema_model.conditional_sample(batch_size, conditions)
        samples = torch.clamp(samples, -1, 1)
        samples = (samples + 1) * 0.5
        samples = dataset.unnormalize(samples)
        samples = samples.detach().cpu().numpy()

    saver = WorldSaver()
    snap = _snapshot_env(env)

    rewards_batch = []
    for b in range(samples.shape[0]):
        saver.restore()
        _restore_env(env, snap)
        _, _, _, reward = execute(samples[b], env, idx=b)
        rewards_batch.append(reward)

    rewards_batch = np.asarray(rewards_batch, dtype=np.float64)
    e_p, e_tilt, log_z, ess, w = _snis_from_rewards(
        rewards_batch, beta=beta, max_log_h=max_log_h
    )
    return e_p, e_tilt, log_z, ess, rewards_batch, w


total_distance = []
def eval_episode(guide, env, dataset, traj_agg_tree, idx=0, args=None):
    state = env.reset()

    # samples_full_list = []
    obs_dim = dataset.obs_dim

    samples = torch.Tensor(state[..., :-4])
    samples = (samples - dataset.mins) / (dataset.maxs - dataset.mins + 1e-8)
    samples = samples[None, None, None].cuda()
    samples = (samples - 0.5) * 2  # [0,1] -> [-1,1]

    conditions = [
           (0, obs_dim, samples),
    ]

    rewards = 0
    frames = []

    total_samples = []
    

    for i in range(4):
        stack = env.goal[env.progress]
        global_place = env.global_put_place[stack]
        local_place = env.local_put_place[stack]
        cond_idx = 0
        # samples = samples_orig = trainer.ema_model.conditional_sample(args.batch_size, conditions)
        samples = samples_orig = trainer.ema_model.guided_conditional_sample(guide, args.batch_size, conditions, cond_idx, stack, global_place[:2], local_place[:2], pg=args.pg, pg_scale=args.pg_scale, guide_step=args.guide_step) # 이거 어떻게 고쳐야 할지...
        tmp_samples = torch.clamp(samples, -1, 1)
        samples_unscale = (tmp_samples + 1) * 0.5
        unnormed_samples = dataset.unnormalize(samples_unscale)
        unnormed_samples = to_np(unnormed_samples)
        # values = -np.abs(unnormed_samples[..., 64:, 7+stack*8:9+stack*8] - place_xy).mean(axis=2).mean(axis=1)
        values = -(np.abs(unnormed_samples[..., 64:, 7+stack*8:9+stack*8] - local_xy).mean(axis=2).mean(axis=1) -1.5 * np.abs(unnormed_samples[..., 64:, 7+stack*8:9+stack*8] - mid_xy).mean(axis=2).mean(axis=1) + 2 * np.abs(unnormed_samples[..., 64:, 7+stack*8:9+stack*8] - global_xy).mean(axis=2).mean(axis=1))  # TODO: Important!! -100  -50

        # best value idx
        best_idx = np.argmax(values)
        print(f"Best idx: {best_idx}, Best value: {values[best_idx]}")
        
        # executing_samples = samples.repeat(args.batch_size, 1, 1)
        samples = torch.clamp(samples, -1, 1)
        samples_unscale = (samples + 1) * 0.5
        samples = dataset.unnormalize(samples_unscale)
        samples = to_np(samples.squeeze(0).squeeze(0))
        
        samples, samples_list, frames_new, reward = execute(samples, env, idx=i)
            
        frames.extend(frames_new)

        # if args.do_generate and reward > 0.5:
        #     np.save(os.path.join(args.gen_dir, "cond_sample_{}.npy".format(idx*4+i)), np.array(samples_list))

        total_samples.extend(samples_list)

        samples = (samples - dataset.mins) / (dataset.maxs - dataset.mins + 1e-8)
        samples = torch.Tensor(samples[None, None, None]).to(samples_orig.device)
        samples = (samples - 0.5) * 2

        conditions = [
               (0, obs_dim, samples),
        ]

        samples_list.append(samples)

        rewards = rewards + reward

        # print("reward: %.4f   " % reward)

        env.progress = env.progress + 1
        
    if args is not None:
        save_dir = os.path.join(args.savepath, "pnwp_cond_samples")
    else:
        save_dir = "pnwp_cond_samples"

    if not osp.exists(save_dir):
        os.makedirs(save_dir)

    if env.save_render:
        frames = np.stack(frames, axis=0)
        vid_savepath = os.path.join(save_dir, "cond_video_writer{}.mp4".format(idx))
        writer = get_writer(vid_savepath)
        for img in frames:
            writer.append_data(img)

        writer.close()

    np.save(os.path.join(save_dir, "cond_sample_{}.npy".format(idx)), np.array(total_samples))

    if args.do_generate:
        if rewards > 1.5:
            np.save(os.path.join(args.gen_dir, "cond_sample_{}.npy".format(idx)), np.array(total_samples))

    # writer = get_writer("video_writer.mp4")
    # for frame in frames:
    #     writer.append_data(frame)

    return rewards


class PosGuide(nn.Module):
    def __init__(self, cube, cube_other):
        super().__init__()
        self.cube = cube
        self.cube_other = cube_other

    def forward(self, x, t):
        cube_one = x[..., 64:, 7+self.cube*8: 7+self.cube*8]
        cube_two = x[..., 64:, 7+self.cube_other*8:7+self.cube_other*8]

        pred = -100 * torch.pow(cube_one - cube_two, 2).sum(dim=-1)
        return pred


def to_np(x):
    return x.detach().cpu().numpy()

# def pad_obs(obs, val=0):
#     state = np.concatenate([np.ones(1)*val, obs])
#     return state
#
# def set_obs(env, obs):
#     state = pad_obs(obs)
#     qpos_dim = env.sim.data.qpos.size
#     env.set_state(state[:qpos_dim], state[qpos_dim:])

parser = argparse.ArgumentParser()
parser.add_argument('--suffix', default='0', type=str, help='save dir suffix')
parser.add_argument('--env_name', default="multiple_cube_kuka_temporal_convnew_real2_128", type=str, help='env name')
parser.add_argument('--data_path', default="kuka_dataset", type=str, help='dataset root path')
parser.add_argument('--random_seed', default=128, type=int, help="random seed")
parser.add_argument('--batch_size', default=32, type=int, )

parser.add_argument('--use_tree', action='store_true', help='use tree')
parser.add_argument('--use_sub_tree',  action='store_true')
parser.add_argument('--use_seq_tree',  action='store_true')
parser.add_argument('--freq', type=int, default=10)
parser.add_argument('--tree_lambda', type=float, default=0.98)
parser.add_argument('--one_minus_alpha', type=float, default=0.002)
parser.add_argument('--diffusion_step', type=int, default=100)
parser.add_argument('--pg', action='store_true')
parser.add_argument('--pg_scale', type=float, default=0.5)
parser.add_argument('--guide_step', type=int, default=1)
parser.add_argument('--sample_ub', type=int, default=52)
parser.add_argument('--sample_jump_size', type=int, default=4)
parser.add_argument('--gpuid', default=0, type=int, help='gpu id')

parser.add_argument('--save_render', action='store_true', help='save render')
parser.add_argument('--eval_times', default=100, type=int, help='evaluation times')
parser.add_argument('--do_generate', action='store_true', help='do generate')
parser.add_argument('--diffusion_epoch', default=650, type=int, help="diffusion epoch")
parser.add_argument('--tilt_beta', default=1.0, type=float, help='h(tau)=exp(beta*R) beta')
parser.add_argument('--max_log_h', default=None, type=float, help='optional clip for beta*R')
parser.add_argument('--fast_sim', action='store_true', help='disable per-step sleep in env for faster rollout')
parser.add_argument('--sim_steps', default=20, type=int, help='physics substeps per env.step')
args = parser.parse_args()

if args.fast_sim:
    # Keep physics stepping but remove real-time pacing delay.
    pick_env_pnwp_module.time.sleep = lambda _: None

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpuid)

seed = args.random_seed
np.random.seed(seed)
torch.cuda.manual_seed(seed)

#### dataset
env_name = args.env_name
H = 128
T = 1000
dataset = KukaDataset(H)

diffusion_path = f'logs/{env_name}/'

weighted = 5.0
savepath = f'logs/{env_name}/plans_tilted{weighted}_{H}_{T}_b{args.batch_size}/pick2put/{args.suffix}'
utils.mkdir(savepath)

args.savepath = savepath

## dimensions
obs_dim = dataset.obs_dim
# act_dim = 0

print(args)

#### model
# model = MixerUnet(
#     dim = 32,
#     image_size = (H, obs_dim),
#     dim_mults = (1, 2, 4, 8),
#     channels = 2,
#     out_dim = 1,
# ).cuda()

model = TemporalUnet(
    horizon = H,
    transition_dim = obs_dim,
    cond_dim = H,
    dim = 128,
    dim_mults = (1, 2, 4, 8),
).cuda()


diffusion = GaussianDiffusion(
    model,
    channels = 2,
    image_size = (H, obs_dim),
    timesteps = T,   # number of steps
    loss_type = 'l1'    # L1 or L2
).cuda()

#### load reward and value functions
# reward_model, *_ = utils.load_model(reward_path, reward_epoch)
# value_model, *_ = utils.load_model(value_path, value_epoch)
# value_guide = guides.ValueGuide(reward_model, value_model, discount)
env = PickandPutEnv(conditional=False, save_render=args.save_render)
if args.sim_steps != 20:
    _override_env_step_sim_steps(env, args.sim_steps)

trainer = Trainer(
    diffusion,
    dataset,
    env,
    train_batch_size = 32,
    train_lr = 2e-5,
    train_num_steps = 700000,         # total training steps
    gradient_accumulate_every = 2,    # gradient accumulation steps
    ema_decay = 0.995,                # exponential moving average decay
    fp16 = False,                     # turn on mixed precision training with apex
    results_folder = diffusion_path,
)


print(f'Loading: {args.diffusion_epoch}')
trainer.load(args.diffusion_epoch)
render_kwargs = {
    'trackbodyid': 2,
    'distance': 10,
    'lookat': [10, 2, 0.5],
    'elevation': 0
}

# x = dataset[0][0].view(1, 1, H, obs_dim).cuda()
# conditions = [
#        (0, obs_dim, x[:, :, :1]),
# ]
trainer.ema_model.eval()
# tilted 평가에서는 non-guided 샘플만 사용하므로 guide 모델 로드는 생략
guide = None

if args.do_generate:
    gen_dir = os.path.join(args.savepath, "gen_dataset")
    args.gen_dir = gen_dir
    if not osp.exists(gen_dir):
        os.makedirs(gen_dir)

rewards =  []

max_rewards = 0.
max_std = 0.
max_id = 0

# Measure time
start_time = time.perf_counter()

e_p_list = []
e_tilt_list = []
ess_ratio_list = []
max_r_list = []

for i in tqdm(range(args.eval_times)):
    e_p, e_tilt, log_z, ess, rewards_batch, w = eval_tilted_episode(
        env=env,
        dataset=dataset,
        trainer=trainer,
        batch_size=args.batch_size,
        beta=args.tilt_beta,
        max_log_h=args.max_log_h,
        seed=args.random_seed + i,
    )
    e_p_list.append(e_p)
    e_tilt_list.append(e_tilt)
    ess_ratio_list.append(ess / args.batch_size)
    max_r_list.append(float(np.max(rewards_batch)))

    print(
        f"[ep {i}] E_p[R]={e_p:.4f}, E_tilde[R]={e_tilt:.4f}, "
        f"maxR={np.max(rewards_batch):.4f}, ESS_ratio={ess/args.batch_size:.4f}, max_w={np.max(w):.4f}",
        flush=True,
    )

end_time = time.perf_counter()

print("\n===== Tilted Evaluation Summary =====")
print(f"episodes: {args.eval_times}")
print(f"batch_size: {args.batch_size}")
print(f"tilt_beta: {args.tilt_beta}")
print(f"mean E_p[R]: {np.mean(e_p_list):.6f}")
print(f"mean E_tilde[R]: {np.mean(e_tilt_list):.6f}")
print(f"mean max R in samples: {np.mean(max_r_list):.6f}")
print(f"mean ESS ratio: {np.mean(ess_ratio_list):.6f}")
print(f"Execution time: {end_time - start_time:.6f} seconds")

csv_path = os.path.join(args.savepath, "tilted_eval_metrics.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["episode", "E_p_R", "E_tilde_R", "ESS_ratio", "max_R"])
    for i, (e_p, e_tilt, ess_ratio, max_r) in enumerate(
        zip(e_p_list, e_tilt_list, ess_ratio_list, max_r_list)
    ):
        writer.writerow([i, e_p, e_tilt, ess_ratio, max_r])

    writer.writerow([])
    writer.writerow(["summary", "value"])
    writer.writerow(["episodes", args.eval_times])
    writer.writerow(["batch_size", args.batch_size])
    writer.writerow(["tilt_beta", args.tilt_beta])
    writer.writerow(["mean_E_p_R", float(np.mean(e_p_list))])
    writer.writerow(["mean_E_tilde_R", float(np.mean(e_tilt_list))])
    writer.writerow(["mean_max_R_in_samples", float(np.mean(max_r_list))])
    writer.writerow(["mean_ESS_ratio", float(np.mean(ess_ratio_list))])
    writer.writerow(["execution_time_sec", float(end_time - start_time)])

print(f"saved csv: {csv_path}")
