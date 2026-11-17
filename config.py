CONFIG = {
    "env_id": "Pendulum-v1",
    "iterations": 1024,
    "batch_size": 128,
    "fresh_data_ratio": 1 / 16, 
    "model_path": None,
    "num_envs": 4,
    "hidden_dim": 64,
    "learning_rate": 1e-2,
    "max_grad_norm": 1,
    "temperature_start": 3,
    "temperature_end": 1,
    "temperature_decay_fraction": 0.33,
}
