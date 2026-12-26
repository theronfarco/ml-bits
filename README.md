# ML-Bits

Learning machine learning from scratch through small, simple C implementations.

## Linear Regression with Gradient Descent in C

A small C implementation of **univariate linear regression** trained with **gradient descent**. The program learns the weight (`w`) and bias (`b`) of a straight-line model from a small training dataset.

The gradients are estimated numerically using the **forward finite-difference method**, rather than being calculated analytically.

### What this program does

The training data follows the relationship:

$y = 0.5x$

The program starts with random values for `w` and `b`, measures the prediction error, and repeatedly adjusts both parameters to reduce that error.

The expected values after successful convergence are approximately:

``` text
w = 0.5
b = 0.0
```

The exact printed values can vary because the initial parameters are random.

### Dataset

The dataset is stored as an array of `(x, y)` pairs:

| Input (`x`) | Target (`y`) |
| --- | --- |
| 0 | 0.0 |
| 1 | 0.5 |
| 2 | 1.0 |
| 3 | 1.5 |
| 4 | 2.0 |


There are five training samples. The program obtains the number of samples with:

``` c
size_t train_count = sizeof(train) / sizeof(train[0]);
```

### Mathematical model

This is a linear model with one input feature:

$$
\hat{y} = wx + b
$$

Where:

-   $x$ is the input.
-   $\hat{y}$ is the model's prediction.
-   $w$ is the weight (slope).
-   $b$ is the bias (intercept).

The goal is to find values of (w) and (b) that make the predictions as close as possible to the target values.

### Cost function: Mean Squared Error

The program uses **Mean Squared Error (MSE)** to measure prediction error:

$$
J(w, b) = \frac{1}{N} \sum_{i = 1}^{N} (wx_{i} + b - y_{i})^2
$$

Where:

-   $N$ is the number of training samples.
-   $(x_{i})$ is the input of sample (i).
-   $(y_{i})$ is the target of sample (i).
-   $(wx_{i}+b)$ is the prediction for sample (i).

For each sample, the program calculates the difference between the prediction and target, squares that difference, and adds it to the total. It then divides the total by the number of samples.

``` c
float d = y - train[i][1];
result += d * d;

result /= train_count;
```

Squaring the error makes negative and positive errors contribute positively, and gives larger errors a greater penalty.

A lower cost means the model's predictions are closer to the targets. A cost of zero means every training prediction is exact.

### Gradient descent

**Gradient descent** is an optimization algorithm used to minimize the cost function.

The parameters are updated iteratively in the direction that reduces the cost:

$$
w_{\text{new}} = w - \alpha \frac{\partial J}{\partial w}
$$

$$
b_{\text{new}} = b - \alpha \frac{\partial J}{\partial b}
$$

Where:

-   $\alpha$ is the learning rate (`rate`).
-   $\frac{\partial J}{\partial w}$ is the partial derivative of the cost with respect to the weight.
-   $\frac{\partial J}{\partial b}$ is the partial derivative of the cost with respect to the bias.

The learning rate controls the size of each update. If it is too large, training can overshoot the minimum or diverge. If it is too small, training can be very slow.

In the program:

``` c
w -= rate * dw;
b -= rate * db;
```

Both gradients are calculated before either parameter is updated, so both updates use the same parameter values from the beginning of that iteration.

### Numerical differentiation: finite differences

Instead of deriving the gradients analytically, this implementation estimates them using the **forward finite-difference approximation**.

For a function (J), its derivative can be approximated by:

$$
f'(x) \approx \frac{f(x + \epsilon) - f(x)}{\epsilon}
$$

Applying this to the cost function gives:

$$
\frac{\partial J}{\partial w} \approx \frac{J(w + \epsilon, b) - J(w, b)}{\epsilon}
$$

$$
\frac{\partial J}{\partial b} \approx \frac{J(w, b + \epsilon) - J(w, b)}{\epsilon}
$$

Here, ($\epsilon$) is a small positive value (`eps`).

The corresponding code is:

``` c
float dw = (cost(w + eps, b) - cost(w, b)) / eps;
float db = (cost(w, b + eps) - cost(w, b)) / eps;
```

This method estimates how much the cost changes when one parameter is increased slightly while the other is held constant.

### Why use `eps`?

The value of `eps` determines the size of the small parameter change used to estimate the derivative.

-   If `eps` is too large, the estimate may be inaccurate because it measures change over too large an interval.
-   If `eps` is too small, floating-point rounding and cancellation can make the estimate inaccurate.
-   A practical value depends on the scale of the parameters and the numerical precision being used.

This is a **numerical approximation**, not the exact derivative.

### Training configuration

The program uses the following settings:

| Variable | Value | Purpose |
| --- | --- | --- |
| `eps` | `1e-3` | Finite-difference step size |
| `rate` | `1e-2` | Gradient descent learning rate |
| Iterations | `1000` | Number of parameter updates |
|  Initial `w` | Random in `[0, 10]` | Starting weight |
| Initial `b` | Random in `[0, 5]` | Starting bias |


The random number generator is seeded using `srand(time(0))`. To make the initialization repeatable while experimenting, replace it with a fixed seed, for example:

``` c
srand(69);
```

### Techniques and concepts

-   **Linear regression:** fitting a linear relationship between an input and a target.
-   **Mean Squared Error:** measuring the average squared prediction error.
-   **Gradient descent:** iteratively updating model parameters to minimize a cost function.
-   **Partial derivatives:** measuring how the cost changes with respect to one parameter at a time.
-   **Finite differences:** estimating derivatives numerically.
-   **Parameter initialization:** choosing starting values for the model's weight and bias.
-   **Iteration-based optimization:** repeating parameter updates to approach a minimum.

### Build and run

Compile with a C compiler:

``` sh
clang -Wall -Wextra -Werror main.c -o main
```

Run:

``` sh
./main
```

The program prints the initial cost, followed by the cost, weight, and bias after each training iteration. At the end, it prints the final weight.
