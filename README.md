# DQN CartPole (Gymnasium + PyTorch)

Minimal working DQN example for CartPole-v1 using Gymnasium and PyTorch, including training with replay buffer/target network and separate evaluation (with optional rendering).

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
- Train and save model: `python dqn_cartpole.py --mode train --train-episodes 500 --model-path dqn_cartpole.pt`
- Resume training from a saved model: `python dqn_cartpole.py --mode train --resume-from dqn_cartpole.pt --model-path dqn_cartpole.pt`
- Evaluate a saved model (greedy policy): `python dqn_cartpole.py --mode eval --model-path dqn_cartpole.pt --eval-episodes 5 --render`
- Training uses epsilon-greedy with replay buffer and periodically synced target network; evaluation runs greedy actions only.

## Project structure
- `requirements.txt`: Python dependencies (Gymnasium, PyTorch, NumPy, Matplotlib, tqdm).
- `.gitignore`: Standard Python ignores.
- `README.md`: Project overview and usage instructions.
- `dqn_cartpole.py`: Train/eval script with DQN, replay buffer, target network sync, model saving/loading, and optional rendering during evaluation.

## Next steps
- Plot training reward curves and evaluation metrics.
- Tune hyperparameters (learning rate, epsilon decay, target update frequency).
- Extend evaluation with video recording or success-rate tracking.
