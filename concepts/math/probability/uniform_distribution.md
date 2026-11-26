# Uniform Distribution

Events following a **uniform distribution** assign equal probability to every possible outcome—each individual outcome is equally likely (for example, rolling a fair die).

## Probability Mass Function

For a discrete uniform distribution over $N$ equally likely outcomes, each outcome $x$ has probability:

```math
P(X = x) = \frac{1}{N}
```

where $N$ is the total number of outcomes. For any two outcomes $x_1$ and $x_2$ in the distribution, their probabilities are equal:

```math
P(X = x_1) = P(X = x_2)
```

## Mean and Variance

* **Mean (Expected Value):**

```math
E(X) = \sum_{x} x \, P(X = x)
```

* **Variance:**

```math
\text{Var}(X) = E(X^2) - [E(X)]^2
```

## Shortcomings

* The expected value $E(X)$ can give little practical insight—for instance, the average of outcomes may not even be a valid outcome itself (such as $3.5$ on a six-sided die).
* Mean and variance can feel unintuitive on their own when every outcome is flatly spread across the range rather than clustered around a central peak.



## Reference 

1. https://www.youtube.com/watch?v=Uks98M-dxqM
2. https://www.youtube.com/watch?v=3C9mpj-NYgo