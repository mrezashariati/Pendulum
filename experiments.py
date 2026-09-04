import numpy as np
from scipy.stats import Normal
import matplotlib.pyplot as plt
import torch

t = torch.empty(size=(8,))
ones = torch.ones(size=(8,))
print(ones)
print(torch.cat([t, ones]))
