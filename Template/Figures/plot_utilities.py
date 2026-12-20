# Generates utilities.png (Fig. 3.3): expected utilities of Block, Send and Check
# over the prior theta_i at the first round (w = 1), with the pdf of the priors.
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# Model parameters (as in the caption of Fig. 3.3)
v, K, a, beta = 0.4, 0.4, 0.90, 0.5
mu, sigma = 0.3, 0.3          # sigma^2 = 0.09

theta = np.linspace(0, 1, 200)
q = (beta*v) / (beta*v + (a*theta + (1-a)*(1-theta))*(1-v))   # q_{i0}, w = 1

plt.plot(theta, stats.norm.pdf(theta, mu, sigma), label=r'Gaussian pdf of $\theta_i$')
plt.plot(theta, q, "--", label=r'$U_{i}(B)$')
plt.plot(theta, 1-q, "-.", label=r'$U_{i}(S)$')
plt.plot(theta, [1-K]*len(theta), ":", color="red", label=r'$U_{i}(C)$')
plt.xlim([0, 1])
plt.ylim([0, 1.4])
plt.xlabel(r'prior opinion $\theta_i$')
plt.legend(loc='lower center')
plt.savefig('utilities.png')
