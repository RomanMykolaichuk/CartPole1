# DQN CartPole (Gymnasium + PyTorch)

Simple scaffold for experimenting with a DQN agent on the CartPole-v1 environment using Gymnasium and PyTorch.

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
- Run the script: `python dqn_cartpole.py`
- Note: the script is a skeleton with TODO markers for the DQN implementation.

## Project structure
- `requirements.txt`: Python dependencies (Gymnasium, PyTorch, NumPy, Matplotlib, tqdm).
- `.gitignore`: Standard Python ignores.
- `README.md`: Project overview and usage instructions.
- `dqn_cartpole.py`: Skeleton entry point for training and evaluating DQN on CartPole.

## Next steps
- Implement the DQN algorithm (network, replay buffer, target updates).
- Add model saving/loading.
- Plot training reward curves and evaluation metrics.
