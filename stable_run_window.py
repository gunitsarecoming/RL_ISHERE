import gymnasium as gym
import numpy as np
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
from torch.version import cuda

from wrapper import Sg_Wrap
import mujoco

## make enviroment
env = gym.make("CartPole-v1")
env= Sg_Wrap(env)

## make agent
policy_kwargs = dict(net_arch=[25, 25])
#
# env = gym.make("CartPole-v1", render_mode= 'human')
# env= Sg_Wrap(env)
# load_path= r'C:\Users\USER\PycharmProjects\WelcomeScreen\RL_ISHERE\model_weights.zip'
# model= PPO.load(load_path,env=env, verbose=1)
model = PPO('MlpPolicy', env, verbose=1,policy_kwargs=policy_kwargs,
            device='cuda')
# # start
model.learn(total_timesteps=100_000)
model.save(r'C:\Users\USER\PycharmProjects\WelcomeScreen\RL_ISHERE\model_weights')