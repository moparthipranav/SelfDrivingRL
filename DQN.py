import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple, deque
import random
from torch import optim
import math
import matplotlib.pyplot as plt
import matplotlib
from itertools import count
from pathlib import Path
import argparse
import time
from self_driving_env import BrowserSelfDrivingEnv

# set up matplotlib
is_ipython = 'inline' in matplotlib.get_backend()
if is_ipython:
    from IPython import display

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Building Replay Memory
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
    
    def push(self, *args):
        """Saving a transition"""
        self.memory.append(Transition(*args))
    
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)
    
# Defining the DQN class
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    # Called with either one element to determine the next action or a batch during optimization
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)
    

BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.01
EPS_DECAY = 2500
TAU = 0.005
LR = 3e-4

env = BrowserSelfDrivingEnv()
n_actions = env.action_size
n_observations = env.state_size

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)
MODEL_DIR = Path("artifacts")
CHECKPOINT_PATH = MODEL_DIR / "dqn_policy.pt"

steps_done = 0

def select_action(state):
    global steps_done
    sample = random.random()
    # At the beginning, the agent does not know about the actions, It justs chooses from the actions which it feels are important. 
    # Implementing the Exponential Epsilon-Greedy exploitation. It balances the trande-off between exploration and exploitation
    eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1 * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1,1)   # Chooses an action which it percieves as best from the current knowledge
    else:
        return torch.tensor([[env.action_space_sample()]], device=device, dtype=torch.long)   # chooses a random action

episode_durations = []

def plot_durations(show_result=False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy())
    # Take 100 episode averages and plot them too
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())

    plt.pause(0.001)  # pause a bit so that plots are updated
    if is_ipython:
        if not show_result:
            display.display(plt.gcf())
            display.clear_output(wait=True)
        else:
            display.display(plt.gcf())

# Code for model optimization
def optimize_model():
    if len(memory) < BATCH_SIZE:
        return 
    transitions = memory.sample(BATCH_SIZE)
    # Transpose the batch
    batch = Transition(*zip(*transitions))  # a smart trick to transpose the list and convert the list of 128 tuples into 4 big tuples

    non_final_mask = torch.tensor(tuple(map(lambda s : s is not None, batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states_list = [s for s in batch.next_state if s is not None]

    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    state_action_values = policy_net(state_batch).gather(1, action_batch)

    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        if non_final_next_states_list:
            non_final_next_states = torch.cat(non_final_next_states_list)
            next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
    
    # Computing the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Computing the Huber loss
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping for smooth flow of gradients
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()


def save_checkpoint(path=CHECKPOINT_PATH):
    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "policy_net_state_dict": policy_net.state_dict(),
            "target_net_state_dict": target_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "steps_done": steps_done,
            "n_observations": n_observations,
            "n_actions": n_actions,
            "action_meanings": env.action_meanings,
            "episode_durations": episode_durations,
        },
        path,
    )
    print(f"Saved policy checkpoint to {path}")


def load_checkpoint(path=CHECKPOINT_PATH):
    global steps_done
    checkpoint = torch.load(path, map_location=device)
    policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
    target_net.load_state_dict(checkpoint["target_net_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    steps_done = checkpoint.get("steps_done", 0)
    episode_durations.clear()
    episode_durations.extend(checkpoint.get("episode_durations", []))
    print(f"Loaded policy checkpoint from {path}")


def choose_policy_action(state_values):
    state_tensor = torch.tensor(state_values, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        action_index = policy_net(state_tensor).argmax(dim=1).item()
    return action_index, env.action_meanings[action_index]


def predict_policy(state_values):
    state_tensor = torch.tensor(state_values, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        q_values = policy_net(state_tensor).squeeze(0)
        action_index = q_values.argmax().item()
    return action_index, env.action_meanings[action_index], q_values.tolist()


def train(num_episodes=None, save_path=CHECKPOINT_PATH):
    print("Bridge server running at http://127.0.0.1:8765")
    print("Open index.html with ?mode=python so the browser can answer reset/step commands.")

    if num_episodes is None:
        num_episodes = 600 if torch.cuda.is_available() else 50

    try:
        for i_episodes in range(num_episodes):
            state, info = env.reset()
            state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

            for t in count():
                action = select_action(state)
                observation, reward, terminated, truncated, step_info = env.step(action.item())
                reward = torch.tensor([reward], device=device)
                done = terminated or truncated

                if done:
                    next_state = None
                else:
                    next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

                memory.push(state, action, next_state, reward)
                state = next_state if next_state is not None else state

                optimize_model()

                target_net_state_dict = target_net.state_dict()
                policy_net_state_dict = policy_net.state_dict()
                for key in policy_net_state_dict:
                    target_net_state_dict[key] = policy_net_state_dict[key] * TAU + target_net_state_dict[key] * (1 - TAU)
                target_net.load_state_dict(target_net_state_dict)

                if done:
                    episode_durations.append(t + 1)
                    print(
                        f"Episode {i_episodes + 1}/{num_episodes} "
                        f"finished after {t + 1} steps with score {step_info.get('score', 0):.2f}"
                    )
                    plot_durations()
                    break

        print("Complete")
        plot_durations(show_result=True)
        plt.ioff()
        plt.show()
        save_checkpoint(save_path)
    finally:
        env.close()


def serve_policy(checkpoint_path=CHECKPOINT_PATH):
    load_checkpoint(checkpoint_path)
    env.set_policy_callback(
        predict_policy,
        {
            "actionMeanings": env.action_meanings,
            "stateSize": n_observations,
            "actionSize": n_actions,
        },
    )
    print("Policy server running at http://127.0.0.1:8765")
    print("Open index.html?mode=policy to let the browser query the trained model.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping policy server.")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "serve"], default="train")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_PATH))
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if args.mode == "train":
        train(num_episodes=args.episodes, save_path=checkpoint_path)
    else:
        serve_policy(checkpoint_path=checkpoint_path)

    






