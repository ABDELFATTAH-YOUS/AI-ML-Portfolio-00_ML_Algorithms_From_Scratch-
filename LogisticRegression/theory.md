Logistic Regression: 
Today we'll explore Logistic Regression - one of the fundamental machine learning algorithms for classification tasks
Logistic Regression is a supervised machine learning algorithm used for binary classification problems. Unlike Linear Regression which predicts continuous values, Logistic Regression predicts categorical outcomes like:
      Alive (1) vs. Deceased (0)
      Happy (1) vs. Sad (0)
      Malignant (1) vs. Benign (0)
The Algorithm Process
After data preprocessing (cleaning, encoding categorical features, and scaling), the model:
       Initializes random weights (w) and bias (b)
       Computes the linear combination: z = w·x + b
       Applies the sigmoid function to convert z to a probability (0-1)
       Makes predictions using a threshold (typically 0.5)
       Calculates loss and uses gradient descent to optimize weights
Mathematical 
Model Function
z = W·X + b
      W: Weight vector (initialized randomly)
      X: Feature vector
      b: Bias term (initialized randomly)
Sigmoid Function
σ(z) = 1 / (1 + e^(-z))
Converts any real number to range (0,1)
Loss Function (for single example)
text
Loss = -[y log(ŷ) + (1 - y) log(1 - ŷ)]

      ŷ: Predicted probability
      y: True label (0 or 1)
Cost Function 
Cost = -(1/m) Σ [y⁽ⁱ⁾ log(ŷ⁽ⁱ⁾) + (1 - y⁽ⁱ⁾) log(1 – ŷ⁽ⁱ⁾)]
m : is the number of training examples
Gradient Descent Updates
w = w - lr * dcost/dw
b = b - lr * dcost/db
      lr: Learning rate (typically small  0.01) if we let it big we will have a ouvershoting (we will jump the optimize point)

The partial derivatives simplify to:
    dcost/dw = (1/m) Σ (ŷ⁽ⁱ⁾ - y⁽ⁱ⁾) * x⁽ⁱ⁾
    dcost/db = (1/m) Σ (ŷ⁽ⁱ⁾ - y⁽ⁱ⁾)
Practical Example
Dataset
 Tumor Size(mm)        Age    Status
      5                80       0
      6                10       1
      5                20       1
      15               20       0


Predictions Needed
Tumor Size (mm)       Age    Status
      10               90       ?
      5                29       ?


Initial Parameters
    • w₁ = 0 (weight for tumor size)
    • w₂ = 0 (weight for age)
    • b = 0 (bias)
    • Learning rate (lr) = 0.01
    • Threshold = 0.5
Step-by-Step Training
Epoch 1
Example 1:
    • Features: x₁=5, x₂=80, y=0
    • z = (0×5) + (0×80) + 0 = 0
    • ŷ = 1/(1+e⁰) = 1/2 = 0.5
    • Since ŷ ≥ 0.5, predicted class = 1
    • Error: Actual=0, Predicted=1
    • Loss = -[0×log(0.5) + (1-0)×log(1-0.5)] = -log(0.5) ≈ 0.693
Example 2:
    • Features: x₁=6, x₂=10, y=1
    • z = (0×6) + (0×10) + 0 = 0
    • ŷ = σ(0) = 0.5
    • Since ŷ ≥ 0.5, predicted class = 1
    • Error: Actual=1, Predicted=1 
    • Loss = -[1×log(0.5) + (1-1)×log(1-0.5)] = -log(0.5) ≈ 0.693
Example 3:
    • Features: x₁=5, x₂=20, y=1
    • z = 0, ŷ = 0.5
    • Predicted class = 1 
    • Loss ≈ 0.693
Example 4:
    • Features: x₁=15, x₂=20, y=0
    • z = 0, ŷ = 0.5
    • Predicted class = 1
    • Error: Actual=0, Predicted=1
    • Loss ≈ 0.693
Calculate Gradients and Update Parameters
Cost Calculation:
Total cost = (0.693 + 0.693 + 0.693 + 0.693)/4 = 0.693
Gradient Calculation:
For w₁: dcost/dw₁ = (1/4)[(0.5-0)×5 + (0.5-1)×6 + (0.5-1)×5 + (0.5-0)×15]
= (1/4)[2.5 + (-3) + (-2.5) + 7.5] = (1/4)×4.5 = 1.125
For w₂: dcost/dw₂ = (1/4)[(0.5-0)×80 + (0.5-1)×10 + (0.5-1)×20 + (0.5-0)×20]
= (1/4)[40 + (-5) + (-10) + 10] = (1/4)×35 = 8.75
For b: dcost/db = (1/4)[(0.5-0) + (0.5-1) + (0.5-1) + (0.5-0)]
= (1/4)[0.5 + (-0.5) + (-0.5) + 0.5] = 0
Parameter Updates:
      w₁ = 0 - 0.01×1.125 = -0.01125
      w₂ = 0 - 0.01×8.75 = -0.0875
      b = 0 - 0.01×0 = 0

Epoch 2 
Example 1:
    • Features: x₁=5, x₂=80, y=0
    • z = (-0.01125×5) + (-0.0875×80) + 0 = -0.05625 - 7.0 = -7.05625
    • ŷ = σ(-7.05625) = 1/(1 + e^(7.05625)) ≈ 0.00086
    • Since ŷ ≈ 0.00086 < 0.5, predicted class = 0 
    • Loss = -[0×log(0.00086) + (1-0)×log(1-0.00086)] = -log(0.99914) ≈ 0.00086
Example 2:
    • Features: x₁=6, x₂=10, y=1
    • z = (-0.01125×6) + (-0.0875×10) + 0 = -0.0675 - 0.875 = -0.9425
    • ŷ = σ(-0.9425) = 1/(1 + e^(0.9425)) ≈ 0.280
    • Since ŷ ≈ 0.280 < 0.5, predicted class = 0
    • Error: Actual=1, Predicted=0 
    • Loss = -[1×log(0.280) + (1-1)×log(1-0.280)] = -log(0.280) ≈ 1.273
Example 3:
    • Features: x₁=5, x₂=20, y=1
    • z = (-0.01125×5) + (-0.0875×20) + 0 = -0.05625 - 1.75 = -1.80625
    • ŷ = σ(-1.80625) = 1/(1 + e^(1.80625)) ≈ 0.141
    • Since ŷ ≈ 0.141 < 0.5, predicted class = 0
    • Error: Actual=1, Predicted=0 
    • Loss = -[1×log(0.141) + (1-1)×log(1-0.141)] = -log(0.141) ≈ 1.958
Example 4:
    • Features: x₁=15, x₂=20, y=0
    • z = (-0.01125×15) + (-0.0875×20) + 0 = -0.16875 - 1.75 = -1.91875
    • ŷ = σ(-1.91875) = 1/(1 + e^(1.91875)) ≈ 0.128
    • Since ŷ ≈ 0.128 < 0.5, predicted class = 0 ✓
    • Loss = -[0×log(0.128) + (1-0)×log(1-0.128)] = -log(0.872) ≈ 0.138
Calculate Cost for Epoch 2
Total cost = (0.00086 + 1.273 + 1.958 + 0.138)/4 = 3.36986/4 ≈ 0.8425
Gradient Calculation for Epoch 2
For w₁:
dcost/dw₁ = (1/4)[(0.00086-0)×5 + (0.280-1)×6 + (0.141-1)×5 + (0.128-0)×15]
= (1/4)[0.0043 + (-0.720)×6 + (-0.859)×5 + 0.128×15]
= (1/4)[0.0043 - 4.32 - 4.295 + 1.92]
= (1/4)[-6.6907] = -1.6727
For w₂:
∂cost/dw₂ = (1/4)[(0.00086-0)×80 + (0.280-1)×10 + (0.141-1)×20 + (0.128-0)×20]
= (1/4)[0.0688 + (-0.720)×10 + (-0.859)×20 + 0.128×20]
= (1/4)[0.0688 - 7.20 - 17.18 + 2.56]
= (1/4)[-21.7512] = -5.4378
For b:
dcost/db = (1/4)[(0.00086-0) + (0.280-1) + (0.141-1) + (0.128-0)]
= (1/4)[0.00086 - 0.720 - 0.859 + 0.128]
= (1/4)[-1.45014] = -0.3625

Update w₁:
w₁ = -0.01125 - 0.01×(-1.6727) = -0.01125 + 0.016727 = 0.005477
Update w₂:
w₂ = -0.0875 - 0.01×(-5.4378) = -0.0875 + 0.054378 = -0.033122
Update b:
b = 0 - 0.01×(-0.3625) = 0 + 0.003625 = 0.003625
Epoch 2
Updated Parameters:
    • w₁ = 0.005477
    • w₂ = -0.033122
    • b = 0.003625



Continue Training
The model would continue this process for multiple epochs (typically hundreds or thousands) until convergence. Each epoch would:
    1. Make predictions with current weights
    2. Calculate loss
    3. Compute gradients
    4. Update parameters
Making Predictions
After training, to predict for new examples:
For (10, 90):
    • z = (-0.01125×10) + (-0.0875×90) + 0 = -0.1125 - 7.875 = -7.9875
    • ŷ = σ(-7.9875) ≈ 0.0003
    • Since 0.0003 < 0.5, predicted status = 0
For (5, 29):
    • z = (-0.01125×5) + (-0.0875×29) + 0 = -0.05625 - 2.5375 = -2.59375
    • ŷ = σ(-2.59375) ≈ 0.069
    • Since 0.069 < 0.5, predicted status = 0
becase the data just 4 resnet is not good

coding with love  
