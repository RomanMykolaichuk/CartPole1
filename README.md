# DQN CartPole (Gymnasium + PyTorch)

Minimal working DQN example for CartPole-v1 using Gymnasium and PyTorch, including training with replay buffer/target network and a simple evaluation run.

## Installation
- Create and activate a virtual environment  
  - Windows:  
    - `python -m venv .venv`  
    - `.venv\Scripts\activate`  
  - Linux/macOS:  
    - `python -m venv .venv`  
    - `source .venv/bin/activate`
- Install dependencies: `pip install -r requirements.txt`

## Usage
- Train and evaluate (renders evaluation episodes): `python dqn_cartpole.py`
- Training uses an epsilon-greedy policy with replay buffer and periodically synced target network; evaluation runs greedy actions.

## Project structure
- `requirements.txt`: Python dependencies (Gymnasium, PyTorch, NumPy, Matplotlib, tqdm).
- `.gitignore`: Standard Python ignores.
- `README.md`: Project overview and usage instructions.
- `dqn_cartpole.py`: Skeleton entry point for training and evaluating DQN on CartPole.

## Next steps
- Add model checkpointing and optional loading.
- Plot training reward curves and evaluation metrics.
- Tune hyperparameters (learning rate, epsilon decay, target update frequency).
