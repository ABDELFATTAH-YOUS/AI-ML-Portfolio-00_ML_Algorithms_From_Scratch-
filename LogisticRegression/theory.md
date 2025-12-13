# Logistic Regression

Today we'll explore **Logistic Regression** – one of the fundamental machine learning algorithms for classification tasks.

Logistic Regression is a supervised machine learning algorithm used for **binary classification problems**.  
Unlike Linear Regression which predicts continuous values, Logistic Regression predicts categorical outcomes like:

- Alive (1) vs. Deceased (0)
- Happy (1) vs. Sad (0)
- Malignant (1) vs. Benign (0)

---

## The Algorithm Process

After data preprocessing (cleaning, encoding categorical features, and scaling), the model:

- Initializes random weights (**w**) and bias (**b**)
- Computes the linear combination  


z = w·x + b

- Applies the sigmoid function to convert `z` to a probability (0–1)
- Makes predictions using a threshold (typically 0.5)
- Calculates loss and uses gradient descent to optimize weights

---

## Mathematical Model

### Model Function


z = W·X + b


Where:
- **W**: Weight vector (initialized randomly)
- **X**: Feature vector
- **b**: Bias term (initialized randomly)

---

## Sigmoid Function


σ(z) = 1 / (1 + e^(-z))


Converts any real number to range **(0, 1)**

---

## Loss Function (for single example)


Loss = -[y log(ŷ) + (1 - y) log(1 - ŷ)]


Where:
- **ŷ**: Predicted probability
- **y**: True label (0 or 1)

---

## Cost Function


Cost = -(1/m) Σ [y⁽ⁱ⁾ log(ŷ⁽ⁱ⁾) + (1 - y⁽ⁱ⁾) log(1 – ŷ⁽ⁱ⁾)]


- **m**: number of training examples

---

## Gradient Descent Updates


w = w - lr * dcost/dw
b = b - lr * dcost/db


- **lr**: Learning rate (typically small, e.g. 0.01)  
If we let it big, we will have **overshooting** (we jump over the optimal point).

### Partial Derivatives


dcost/dw = (1/m) Σ (ŷ⁽ⁱ⁾ - y⁽ⁱ⁾) * x⁽ⁱ⁾
dcost/db = (1/m) Σ (ŷ⁽ⁱ⁾ - y⁽ⁱ⁾)


---

## Practical Example

### Dataset

| Tumor Size (mm) | Age | Status |
|-----------------|-----|--------|
| 5               | 80  | 0      |
| 6               | 10  | 1      |
| 5               | 20  | 1      |
| 15              | 20  | 0      |

---

### Predictions Needed

| Tumor Size (mm) | Age | Status |
|-----------------|-----|--------|
| 10              | 90  | ?      |
| 5               | 29  | ?      |

---

## Initial Parameters

- w₁ = 0 (weight for tumor size)
- w₂ = 0 (weight for age)
- b = 0 (bias)
- Learning rate (lr) = 0.01
- Threshold = 0.5

---

## Step-by-Step Training

### Epoch 1

**Example 1**
- Features: x₁=5, x₂=80, y=0
- ```
  z = (0×5) + (0×80) + 0 = 0


ŷ = 0.5 → Predicted class = 1

Loss ≈ 0.693

Example 2

Features: x₁=6, x₂=10, y=1

ŷ = 0.5 → Predicted class = 1

Loss ≈ 0.693

Example 3

Features: x₁=5, x₂=20, y=1

ŷ = 0.5 → Predicted class = 1

Loss ≈ 0.693

Example 4

Features: x₁=15, x₂=20, y=0

ŷ = 0.5 → Predicted class = 1

Loss ≈ 0.693

Cost (Epoch 1)
Total cost = 0.693

Epoch 2 (Updated Parameters)

w₁ = 0.005477

w₂ = -0.033122

b = 0.003625

Predictions and loss are recalculated, gradients are computed, and parameters are updated again.

Making Predictions

After training:

For (10, 90)

ŷ ≈ 0.0003 → Status = 0


For (5, 29)

ŷ ≈ 0.069 → Status = 0


Because the data is just 4 records, the result is not good.

Final Note

The model would continue this process for many epochs until convergence.

coding with love ❤️
