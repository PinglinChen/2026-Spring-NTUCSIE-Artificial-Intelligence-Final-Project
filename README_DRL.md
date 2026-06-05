# DRL training (DQN)

This folder contains `run_dqn.py` — a script to train a DQN agent on the `TaxiDispatchEnv`.

Quick start

1. Install dependencies (preferably in a venv or conda env):

```bash
pip install -r requirements.txt
```

2. Prepare data (if you want to use real distributions and demand predictor):

```bash
cd linego_group1_demand_prediction
python3 06_build_real_data_dataset.py
python3 07_train_real_data_model.py
```

3. Run training (example):

```bash
python3 run_dqn.py --timesteps 1000000 --save-path models/dqn_linego --use-real-data
```

4. After training, the model is saved to `models/dqn_linego` and a short evaluation is printed.

Notes
- `run_dqn.py` adapts the environment reset/step API to what `stable-baselines3` expects.
- If you want to visualize trajectories, run `python3 kepler.py` after training or running an episode.
- Comparison: run `python3 compare_dqn_vs_heuristics.py --model-path models/dqn_linego --episodes 6 --use-real-data`
- Streamlit: run `streamlit run streamlit.py` or `streamlit run streamlit_all.py`

