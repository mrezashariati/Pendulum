from value_function_approximation import train
from vfa_config import CONFIG
import json
import torch

if __name__ == "__main__":
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device:", device)
    print("hyperparameters:", json.dumps(CONFIG, indent=2), flush=True)
    train({**CONFIG, "device": device})
