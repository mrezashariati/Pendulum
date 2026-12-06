CONFIG = {
    "env_id": "Pendulum-v1",
    "iterations": 200 * 125,  # 250*num_envs episodes are being seen
    "model_path": None,
    "num_envs": 4,
    "hidden_dim": 64,
    "discount_factor": 0.98,
    "learning_rate": 1e-3,
    "update_every": 8,  # env iterations between optimization steps
    "target_update_every": 256,  # optimization steps between target copies
    "log_every": 64,  # optimization steps between log prints
    "init_schedule_scaling": 1 / 20,
    "final_schedule_scaling": 10,
    # "max_grad_norm": 1,
}
