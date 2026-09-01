import numpy as np
from scipy.stats import Normal
import matplotlib.pyplot as plt

p = Normal()
xs = np.linspace(-10, 10, 100)
ys = p.logpdf(xs)
# plt.plot(xs, ys)
# ys = p.pdf(xs)
plt.plot(xs, ys)
plt.show()
