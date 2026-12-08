"""CPU DQN implementation shared by the four frozen variants."""
import random

import numpy as np
import torch
from torch import nn


def seed_cpu(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))


def network(dimension, widths, actions):
    first, second = widths
    return nn.Sequential(nn.Linear(dimension, first), nn.ReLU(),
                         nn.Linear(first, second), nn.ReLU(), nn.Linear(second, actions))


class Replay:
    """Preallocated FIFO ring with uniform sampling without replacement."""

    def __init__(self, capacity, dimension):
        self.states = np.empty((capacity, dimension), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminal = np.empty(capacity, dtype=np.bool_)
        self.cursor = 0
        self.size = 0

    def add(self, state, action, reward, next_state, terminal):
        i = self.cursor
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.terminal[i] = next_state, terminal
        self.cursor = (i+1) % len(self.actions)
        self.size = min(self.size+1, len(self.actions))

    def sample(self, rng, size):
        idx = rng.choice(self.size, size, replace=False)
        return tuple(torch.from_numpy(a[idx]) for a in
                     (self.states,self.actions,self.rewards,self.next_states,self.terminal))


def targets(rewards, terminal, values, discount):
    return rewards + discount * (~terminal) * values


class DQN:
    def __init__(self, dimension, config, n_actions, seed):
        self.config = config
        self.actions = n_actions
        self.act_rng, self.replay_rng = seed_cpu(seed)
        self.online = network(dimension,config['architecture_hidden'],n_actions)
        self.target = network(dimension,config['architecture_hidden'],n_actions)
        self.sync()
        self.target.requires_grad_(False).eval()
        self.optim = torch.optim.Adam(self.online.parameters(),lr=config['learning_rate'])
        self.loss = nn.HuberLoss(delta=config['huber_delta'])
        self.replay = Replay(config['replay_capacity'],dimension)

    def sync(self):
        self.target.load_state_dict(self.online.state_dict())

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.online.parameters())

    def epsilon(self, step):
        start, end = self.config['epsilon_start'], self.config['epsilon_end']
        last = int(self.config['decisions_per_seed']*self.config['epsilon_decay_fraction'])
        fraction = min(1,(step-1)/(last-1))
        return start+(end-start)*fraction

    @torch.inference_mode()
    def greedy(self, state):
        return int(self.online(torch.from_numpy(state)).argmax())

    def action(self, state, step):
        if self.act_rng.random() < self.epsilon(step):
            return int(self.act_rng.integers(self.actions))
        return self.greedy(state)

    def update(self):
        config = self.config
        state, action, reward, next_state, terminal = self.replay.sample(self.replay_rng,config['batch_size'])
        with torch.no_grad():
            wanted = targets(reward,terminal,self.target(next_state).max(dim=1).values,config['discount'])
        actual = self.online(state).gather(1,action[:,None]).squeeze(1)
        loss = self.loss(actual,wanted)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(),config['gradient_clip_l2'],error_if_nonfinite=True)
        self.optim.step()
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError('Non-finite training loss')
        return value
