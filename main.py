from training import train, eval, Policy
import torch

if __name__ == "__main__":
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device:", device)
    model_path = "./checkpoints/1788533559.3860638.pt"
    model = Policy(device=device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    eval(model=model, device=device)
