# Multinomial Distribution

The **multinomial distribution** is a generalization of the **binomial distribution**, which only has two possible outcomes (success/failure). A multinomial distribution can have more than two outcomes.

## Conditions to Satisfy

1. There are $n$ independent trials.
2. Each trial results in one of $k$ **mutually exclusive** outcomes *(mutually exclusive means the outcomes cannot occur at the same time on a single trial—their probabilities do not need to be equal)*.
3. On any single trial, these $k$ outcomes occur with probabilities $p_1, p_2, \dots, p_k$, such that:

```math
\sum_{i=1}^{k} p_i = 1
```

## Probability Mass Function (Equation)

Let the random variable $X_i$ represent the number of occurrences of outcome $i$ (for $i = 1, 2, \dots, k$). Then:

```math
P(X_1 = x_1, X_2 = x_2, \dots, X_k = x_k) = \frac{n!}{x_1! \, x_2! \cdots x_k!} \, p_1^{x_1} p_2^{x_2} \cdots p_k^{x_k}
```

for $x_i \in \{0, 1, 2, \dots, n\}$ and:

```math
\sum_{i=1}^{k} x_i = n
```

## Mean and Variance

* **Mean:** $E(X_i) = n p_i$
* **Variance:** $\text{Var}(X_i) = n p_i (1 - p_i)$

---

## Sampling With vs. Without Replacement

The multinomial equation assumes sampling with replacement, where each outcome has a constant probability $p_i$ on every draw. Sampling without replacement changes the formula because the pool shrinks after each draw, so you count combinations instead of multiplying fixed probabilities $p_i^{x_i}$.

* **Sampling with replacement** puts each drawn item back into the pool before the next draw. The pool stays unchanged, trials remain independent, and outcome probabilities $p_1, p_2, \dots, p_k$ stay constant—which is why the **multinomial distribution** applies.
* **Sampling without replacement** removes each drawn item permanently so it cannot be picked again. The pool shrinks, trials become dependent, and probabilities shift after every pick.

| Feature | With Replacement | Without Replacement |
| :--- | :--- | :--- |
| **Item after draw** | Returned to the pool | Kept out of the pool |
| **Trial probabilities** | Stay constant across draws | Change after each draw |
| **Trial independence** | Independent | Dependent |
| **Count distribution** | Binomial / Multinomial | Hypergeometric / Multivariate Hypergeometric |

### Equation Without Replacement (Multivariate Hypergeometric Distribution)

When sampling $n$ items **without replacement** from a finite population of size $N = \sum_{i=1}^{k} K_i$ (where $K_i$ is the total number of items in category $i$), counts follow the **multivariate hypergeometric distribution** instead of the multinomial distribution:

```math
P(X_1 = x_1, X_2 = x_2, \dots, X_k = x_k) = \frac{\binom{K_1}{x_1}\binom{K_2}{x_2}\cdots\binom{K_k}{x_k}}{\binom{N}{n}}
```

* **Key difference:** Instead of multiplying fixed probabilities $p_1^{x_1} \cdots p_k^{x_k}$, this formula counts combinations from shrinking category sizes $K_1, \dots, K_k$ divided by all ways to choose $n$ items from $N$.
* **Approximation rule:** When the total pool $N$ is very large compared to the sample size $n$ (typically $n \le 0.05 N$), probabilities barely change between draws, and the multinomial equation closely approximates sampling without replacement.



reference: https://www.youtube.com/watch?v=syVW7DgvUaY

