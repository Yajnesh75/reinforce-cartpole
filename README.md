# REINFORCE on CartPole-v1

A from-scratch PyTorch implementation of the **REINFORCE (Monte Carlo Policy Gradient)** algorithm solving OpenAI Gym's `CartPole-v1` environment.

## Overview

REINFORCE is a policy-based Deep Reinforcement Learning algorithm that optimizes the policy directly using gradient ascent on expected discounted returns (reward-to-go).

This project includes:
- `model.py` — Two-layer neural network policy (`Linear -> ReLU -> Linear -> Softmax`) with stochastic action sampling via `Categorical`.
- `train.py` — Full REINFORCE training loop with backwards discounted return calculation, return standardization for stability, and reward curve plotting.
- `watch.py` — Loads the trained weights (`cartpole_reinforce.pt`) and renders the agent playing live.

## Project Structure

```text
reinforce-cartpole/
├── model.py
├── train.py
├── watch.py
├── cartpole_reinforce.pt
├── requirements.txt
├── .gitignore
└── README.md