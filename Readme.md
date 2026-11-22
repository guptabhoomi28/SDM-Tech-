# Math Foundations for Data Science & Machine Learning

Concise study notes with worked examples covering **Vectors**, **Matrices**, **Probability**, and **Gradient Intuition**.

---

## Table of Contents
1. [Vectors](#1-vectors)
2. [Matrices](#2-matrices)
3. [Probability](#3-probability)
4. [Gradient Intuition](#4-gradient-intuition)

---

## 1. Vectors

A **vector** is an ordered list of numbers representing both magnitude (length) and direction. In data science and machine learning, a vector represents a single data point (e.g., a row of features).

### Key Operations
* **Addition & Scalar Multiplication:** Performed element-wise.
* **Dot Product:** Measures similarity or projection between two vectors of equal length:
  $$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i$$
* **L2 Norm (Magnitude):** The Euclidean length of a vector:
  $$\|\mathbf{a}\|_2 = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2}$$

### Example
Let $\mathbf{u} = [3, 4]$ and $\mathbf{v} = [2, -1]$.

* **Dot Product:**
  $$\mathbf{u} \cdot \mathbf{v} = (3)(2) + (4)(-1) = 6 - 4 = 2$$
* **Magnitude of $\mathbf{u}$:**
  $$\|\mathbf{u}\|_2 = \sqrt{3^2 + 4^2} = \sqrt{25} = 5$$

---

## 2. Matrices

A **matrix** is a 2D rectangular grid of numbers arranged in $m$ rows and $n$ columns ($m \times n$). Matrices represent entire datasets or linear transformations (rotating, scaling, or projecting vectors).

### Key Operations
* **Transpose ($A^T$):** Flips rows into columns. If $A$ is $2 \times 3$, then $A^T$ is $3 \times 2$.
* **Matrix Multiplication ($AB$):** Valid only when inner dimensions match: $(m \times k) \cdot (k \times n) \rightarrow (m \times n)$. Each entry is the dot product of a row from $A$ and a column from $B$.
* **Identity Matrix ($I$):** A square matrix with $1$s on the main diagonal and $0$s elsewhere ($AI = A$).

### Example
Multiply $A$ ($2 \times 2$) by $B$ ($2 \times 2$):

$$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad B = \begin{bmatrix} 2 & 0 \\ 1 & 5 \end{bmatrix}$$

$$AB = \begin{bmatrix} (1\cdot2 + 2\cdot1) & (1\cdot0 + 2\cdot5) \\ (3\cdot2 + 4\cdot1) & (3\cdot0 + 4\cdot5) \end{bmatrix} = \begin{bmatrix} 4 & 10 \\ 10 & 20 \end{bmatrix}$$

---

## 3. Probability

**Probability** quantifies uncertainty on a scale from $0$ (impossible) to $1$ (certain).

### Core Concepts
* **Conditional Probability $P(A \mid B)$:** The probability of event $A$ occurring given that event $B$ has already occurred:
  $$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$
* **Bayes' Theorem:** Updates the probability of a hypothesis ($A$) after observing new evidence ($B$):
  $$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$
* **Expected Value $E[X]$:** The long-run weighted average outcome of a random variable:
  $$E[X] = \sum x_i P(x_i)$$

### Example (Bayes' Theorem)
Suppose 1% of emails are spam: $P(\text{Spam}) = 0.01$.
* A filter flags 90% of spam emails: $P(\text{Flag} \mid \text{Spam}) = 0.90$.
* It falsely flags 5% of normal emails: $P(\text{Flag} \mid \text{Not Spam}) = 0.05$.

If an email is flagged, what is the probability it is actually spam?

1. **Total probability of being flagged:**
   $$P(\text{Flag}) = (0.90 \times 0.01) + (0.05 \times 0.99) = 0.009 + 0.0495 = 0.0585$$
2. **Apply Bayes' Theorem:**
   $$P(\text{Spam} \mid \text{Flag}) = \frac{0.90 \times 0.01}{0.0585} \approx 0.1538 \text{ (15.4\%)}$$

---

## 4. Gradient Intuition

A **gradient** ($\nabla f$) is a vector of partial derivatives that points in the direction of the **steepest ascent** (fastest increase) of a multivariable function.

### Why It Matters in Machine Learning
* **Slope Analogy:** In 1D, the derivative $f'(x)$ gives the slope at a point. In higher dimensions, the gradient $\nabla f(x, y) = \left[\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right]$ points uphill in the steepest direction, and its magnitude indicates how steep the slope is.
* **Gradient Descent:** To minimize a loss function (reach the bottom of a valley), move in the **opposite** direction of the gradient:
  $$\theta_{\text{new}} = \theta_{\text{old}} - \alpha \nabla f(\theta_{\text{old}})$$
  *(where $\alpha$ is the learning rate controlling the step size).*

### Example
Consider the loss function $f(x, y) = x^2 + 3y^2$.

1. **Compute partial derivatives:**
   $$\frac{\partial f}{\partial x} = 2x, \quad \frac{\partial f}{\partial y} = 6y$$
2. **Evaluate the gradient at point $(2, 1)$:**
   $$\nabla f(2, 1) = [2(2), 6(1)] = [4, 6]$$
   *Intuition:* From $(2, 1)$, moving in direction $[4, 6]$ increases $f$ the fastest.
3. **Take one Gradient Descent step with learning rate $\alpha = 0.1$:**
   $$\text{New position} = [2, 1] - 0.1[4, 6] = [1.6, 0.4]$$
   The loss decreases from $f(2, 1) = 7$ down to $f(1.6, 0.4) = 3.04$.
