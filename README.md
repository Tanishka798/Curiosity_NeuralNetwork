# 🧠 Curiosity-Driven Neural Network Agent

A reinforcement learning project that implements a **curiosity-driven agent** using a Policy Network and a Forward Model in a custom GridWorld environment. The agent learns to explore its environment not by chasing external rewards — but by being *curious* about what happens next.

---

## 📌 What This Project Does

Instead of using traditional reward signals, this agent is motivated by **intrinsic curiosity** — it prefers to take actions that lead to unexpected outcomes. This is achieved by:

1. **Predicting** the next state given the current state and action (Forward Model)
2. **Measuring surprise** — the difference between predicted and actual next state
3. **Using that surprise as a reward** to guide the Policy Network

The result: an agent that naturally explores unfamiliar regions of the grid.

---

## 🗂️ Project Structure

```
curiosity_nn/
│
├── grid_world.py          # Custom 8×8 GridWorld environment
├── policy_network.py      # Neural network that selects actions (policy)
├── forward_model.py       # Neural network that predicts next state
├── run_policy_agent.py    # Baseline policy agent (no curiosity)
├── run_curious_agent.py   # Curiosity-driven agent (main experiment)
└── curosity_nn.ipynb      # Full notebook: training + visualization
```

---

## 🔧 How It Works

### GridWorld Environment
- An 8×8 grid where the agent starts near the center
- Supports **8 actions**: up, down, left, right, and diagonals
- State = `(x, y)` position of the agent

### Policy Network
- **Input**: Agent position `(x, y)` → 2 neurons
- **Hidden**: Fully connected layer with 32 neurons + ReLU
- **Output**: 8 logits (one per action) → softmax → action probabilities
- Trained with `Adam` optimizer (lr = 0.01)

### Forward Model
- **Input**: Current state `(x, y)` + action → 3 neurons
- **Hidden**: Fully connected layer with 32 neurons + ReLU
- **Output**: Predicted next state `(x', y')`
- Curiosity = prediction error (MSE between predicted and actual next state)

### Curiosity Loop
```
State → Policy Network → Action
State + Action → Forward Model → Predicted Next State
Curiosity Reward = MSE(Predicted, Actual Next State)
Policy is updated to maximize curiosity reward
Forward Model is updated to get better at predicting
```

---

## 📊 Visualizations

The notebook generates three visualizations:

| Plot | Description |
|------|-------------|
| **Agent Movement** | Frame-by-frame grid animation of the agent's path |
| **Exploration Path** | Line plot of `(x, y)` trajectory across all steps |
| **Curiosity Heatmap** | Heat map showing which cells had the highest curiosity intensity |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch matplotlib numpy
```

### Run the curiosity agent

```bash
python run_curious_agent.py
```

### Or open the notebook

```bash
jupyter notebook curosity_nn.ipynb
```

---

## 🧪 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| PyTorch | Neural network (Policy + Forward Model) |
| Matplotlib | Visualization |
| NumPy | Heatmap computation |
| Jupyter | Interactive experimentation |

---

## 💡 Key Concepts

- **Intrinsic Motivation / Curiosity-Driven RL** — reward based on prediction error, not external signal
- **Policy Gradient** — learning which actions to take based on received reward
- **Forward Dynamics Model** — learning to predict the environment's response
- **Exploration vs Exploitation** — curiosity naturally encourages exploration

---

## 📚 References

- [Curiosity-Driven Exploration by Self-Supervised Prediction (Pathak et al., 2017)](https://arxiv.org/abs/1705.05363)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

## 👩‍💻 Author

**Tanishka**  
B.Tech CSE (AI/ML) | Sharda University  

---

> *"Curiosity is the engine of achievement."* — Ken Robinson
