# Maximum Likelihood Estimation, Likelihood, Log-Likelihood, and Negative Log-Likelihood

## 1. Maximum Likelihood Estimation (MLE)

In machine learning and statistics, a model has parameters $\theta$ (such as probabilities in a lookup table or weights in a neural network) that determine how it predicts outcomes from data.

**Maximum Likelihood Estimation (MLE)** is a method for finding the parameter values $\theta$ that make the observed training data most probable under the model.

$$\hat{\theta}_{\text{MLE}} = \arg\max_{\theta} \mathcal{L}(\theta)$$

* **Intuition:** Out of all possible parameter settings $\theta$, pick the one that best explains the data you actually observed.
* **In a bigram language model:** Given character pairs in the training set (for example, names split into character transitions using a `.` start/end token), MLE finds the next-character probability distribution that assigns high probability to the transitions that actually occur in the data.

---

## 2. Likelihood ($\mathcal{L}$)

**Likelihood** measures how plausible a given set of model parameters $\theta$ is in light of the observed dataset.

In a bigram model, we predict the next character given the current character using probabilities $P(x_{t+1} \mid x_t; \theta)$. Assuming transitions across a dataset of $N$ bigrams are combined multiplicatively, the likelihood of the dataset is the **product** of the predicted probabilities for each observed bigram:

$$\mathcal{L}(\theta) = \prod_{i=1}^{N} P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right)$$

* **Range:** Since each probability lies in $[0, 1]$, the product $\mathcal{L}(\theta)$ also lies in $[0, 1]$.
* **Higher is better:** A model that assigns higher probabilities to the true next characters produces a larger likelihood.
* **Why we don't use raw likelihood directly:** Multiplying many numbers between $0$ and $1$ quickly produces a tiny number that can underflow to `0.0` in floating-point arithmetic.

---

## 3. Log-Likelihood ($\ell$)

To avoid multiplying tiny numbers while keeping the exact same optimal parameters, we apply the natural logarithm ($\log$ or $\ln$) to the likelihood:

$$\ell(\theta) = \log \mathcal{L}(\theta) = \sum_{i=1}^{N} \log P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right)$$

### Key Properties
* **Monotonicity:** Because $\log$ is strictly increasing, maximizing $\log \mathcal{L}(\theta)$ gives the exact same $\hat{\theta}$ as maximizing $\mathcal{L}(\theta)$.
* **Products turn into sums:** Using $\log(ab) = \log(a) + \log(b)$ replaces repeated multiplication with addition, improving numerical stability.
* **Values:**
  * If $P = 1.0$, then $\log(1.0) = 0$.
  * If $P < 1.0$, then $\log(P) < 0$ (more negative for smaller probabilities).
  * If $P = 0$, then $\log(0) = -\infty$. Adding small "fake counts" (smoothing) before normalizing probabilities prevents zero probabilities and $-\infty$.

---

## 4. Negative Log-Likelihood (NLL)

Most optimization algorithms (such as gradient descent) are written to **minimize** a loss function rather than maximize a score.

**Negative Log-Likelihood (NLL)** negates the log-likelihood so that lower values mean a better fit to the data:

$$\text{NLL}(\theta) = -\sum_{i=1}^{N} \log P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right)$$

### Mean (Average) NLL Loss
Because a larger dataset has more terms in the sum, people commonly take the **average** across all $N$ bigrams so the loss scale is independent of dataset size:

$$\text{Loss}_{\text{NLL}}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \log P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right)$$

* **Equivalence to MLE:** Minimizing NLL is mathematically equivalent to maximizing log-likelihood and performing MLE:

$$\arg\min_{\theta} \left[ -\frac{1}{N} \sum_{i=1}^{N} \log P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right) \right] = \arg\max_{\theta} \sum_{i=1}^{N} \log P\left(x_i^{(2)} \mid x_i^{(1)}; \theta\right)$$

* **Connection to Cross-Entropy:** When training a neural network with softmax probabilities over classes, minimizing average NLL on the target classes is the same objective as cross-entropy loss.
* **Interpreting the value:**
  * Lower NLL means higher assigned probability on observed examples.
  * For a vocabulary of $V$ tokens with uniform random guesses ($P = \frac{1}{V}$), the baseline loss is $-\log\left(\frac{1}{V}\right) = \log(V)$. A trained model should beat this baseline.

