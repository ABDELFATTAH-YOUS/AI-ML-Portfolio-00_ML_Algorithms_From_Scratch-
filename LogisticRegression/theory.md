# Logistic Regression from Scratch 

Logistic Regression is one of the most fundamental machine learning algorithms used for **binary classification** problems.  
Unlike Linear Regression, which predicts continuous values, Logistic Regression predicts **categorical outcomes**.

---

## Examples of Binary Classification
- Alive (1) vs Deceased (0)
- Happy (1) vs Sad (0)
- Malignant (1) vs Benign (0)

---

##  How Logistic Regression Works

After data preprocessing (cleaning, encoding categorical features, and scaling), the algorithm follows these steps:

1. Initialize weights **W** and bias **b**
2. Compute the linear combination  

z = W·X + b

3. Apply the sigmoid function to convert `z` into a probability
4. Use a threshold (usually **0.5**) to make predictions
5. Compute loss and update parameters using **Gradient Descent**

---

## Mathematical Model

### Linear Model

z = W·X + b


Where:
- **W**: weight vector  
- **X**: feature vector  
- **b**: bias term  

---

##  Sigmoid Function

The sigmoid function maps any real value into the range **(0, 1)**:

σ(z) = 1 / (1 + e^(-z))


This output is interpreted as a **probability**.

---

##  Loss Function (Binary Cross-Entropy)

For a single training example:

Loss = -[ y log(ŷ) + (1 - y) log(1 - ŷ) ]


Where:
- **ŷ**: predicted probability
- **y**: true label (0 or 1)

---

##  Cost Function

For `m` training examples:

Cost = -(1/m) Σ [ y(i) log(ŷ(i)) + (1 - y(i)) log(1 - ŷ(i)) ]


---

##  Gradient Descent Optimization

Parameters are updated as follows:

w = w - lr * dcost/dw
b = b - lr * dcost/db


Where:
- **lr** is the learning rate (commonly `0.01`)
- A large learning rate may cause **overshooting**

### Gradients

dcost/dw = (1/m) Σ (ŷ(i) - y(i)) * x(i)
dcost/db = (1/m) Σ (ŷ(i) - y(i))


---

##  Practical Example

### Dataset

| Tumor Size (mm) | Age | Status |
|-----------------|-----|--------|
| 5               | 80  | 0      |
| 6               | 10  | 1      |
| 5               | 20  | 1      |
| 15              | 20  | 0      |

---

##  Initial Parameters
- w₁ = 0 (Tumor Size)
- w₂ = 0 (Age)
- b = 0
- Learning rate = 0.01
- Threshold = 0.5

---

##  Training Process

During each epoch:
1. Predict probabilities using current parameters
2. Calculate loss
3. Compute gradients
4. Update weights and bias

With such a **small dataset (only 4 samples)**, the model cannot generalize well, which explains unstable or inaccurate predictions.

---

##  Making Predictions

After training, predictions are made as follows:

ŷ = σ(W·X + b)


If:
- `ŷ ≥ 0.5` → Class **1**
- `ŷ < 0.5` → Class **0**

---

##  Important Note

This example is for **educational purposes only**.  
In real-world scenarios, Logistic Regression requires:
- Larger datasets
- Feature scaling
- Proper validation (train/test split)

---

## Final Words

Logistic Regression is simple yet powerful.  
Understanding it **from scratch** builds a strong foundation for more advanced machine learning algorithms.

> coding with love ❤️
