Linear Regression: A Simple Machine Learning Algorithm

Linear Regression is one of the simplest and most fundamental machine learning algorithms. We use features (such as home size or number of rooms) to predict a target value. In our example, we'll predict home prices. We'll work through a practical example while explaining the linear regression algorithm.
What We Will Learn:

    Model Function: y = w₁x₁ + ... + wₙxₙ + b

    Cost Function: cost = (1/m) Σ (predicted_y - true_y)²

    Optimization: How to optimize w and b

Our Dataset Example:

    Size (m)	Rooms	Price ($)
     30	          2	    10,000
     40           2	    20,000
     45	          4  	25,000
     60	          6	    30,000

We want to predict prices for these new houses:

    Size: 30m², Rooms: 3 → Price: ???

    Size: 50m², Rooms: 5 → Price: ???

Linear Regression Workflow:
1) Data Analysis

(We'll skip detailed analysis for this small example with only 4 data points)

    Clean the dataset

    Handle missing values

    Explore data patterns

2) Feature Scaling

For linear regression, we typically scale features to have the same range:

    Z-score standardization

    Min-max scaling

    This ensures all features contribute equally to the model

3) Model Fitting

We feed the data to the linear regression algorithm.
The Core Logic:

We start by initializing random weights to create the linear model: y = w·x + b
For example, we might start with: w = 0 and b = 0

We then optimize these parameters using Gradient Descent.
Key Components:
1) Model Function:

y = w₁x₁ + ... + wₙxₙ + b
This function predicts new prices after optimizing w and b.
2) Cost Function:

cost = (1/m) Σ (predicted_y - true_y)²
This calculates the error in our training to optimize w and b.
3) Learning Rate:

The step size for learning. If it's too large, we might overshoot the optimal point; if it's too small, training will take too long. A typical starting value is 0.001, which can be adjusted.
Gradient Descent Update Rules:

w = w - learning_rate × ∂/∂w(cost)
b = b - learning_rate × ∂/∂b(cost)

Where:
∂/∂wᵢ(cost) = Σ((predicted_y - true_y) × xᵢ)
∂/∂b(cost) = Σ(predicted_y - true_y)
 

                          Training Process Example

Initial values: w₁=0, w₂=0, b=0, learning_rate=0.0001

Epoch 1: ================================================================================

Row 1:
predicted_y = 30×0 + 2×0 + 0 = 0
error = 10,000 - 0 = 10,000 (large error)

Row 2:
predicted_y = 40×0 + 2×0 + 0 = 0
error = 20,000 - 0 = 20,000 (large error)

Row 3:
predicted_y = 45×0 + 4×0 + 0 = 0
error = 25,000 - 0 = 25,000 (large error)

Row 4:
predicted_y = 60×0 + 6×0 + 0 = 0
error = 30,000 - 0 = 30,000 (large error)


                       Mean Squared Error (MSE)

MSE = (1/4) × [(10,000)² + (20,000)² + (25,000)² + (30,000)²]
= (1/4) × [100,000,000 + 400,000,000 + 625,000,000 + 900,000,000]
= (1/4) × 2,025,000,000
= 506,250,000


                        Calculate Gradients

∂J/∂w₁ = (2/4) × [(-10,000×30) + (-20,000×40) + (-25,000×45) + (-30,000×60)]
= 0.5 × [(-300,000) + (-800,000) + (-1,125,000) + (-1,800,000)]
= 0.5 × (-4,025,000)
= -2,012,500

w₁_new = 0 - 0.0001 × (-2,012,500) = 0 + 201.25 = 201.25

∂J/∂w₂ = (2/4) × [(-10,000×2) + (-20,000×2) + (-25,000×4) + (-30,000×6)]
= 0.5 × [(-20,000) + (-40,000) + (-100,000) + (-180,000)]
= 0.5 × (-340,000)
= -170,000

w₂_new = 0 - 0.0001 × (-170,000) = 0 + 17 = 17

∂J/∂b = (2/4) × [(-10,000) + (-20,000) + (-25,000) + (-30,000)]
= 0.5 × (-85,000)
= -42,500

b_new = 0 - 0.0001 × (-42,500) = 0 + 4.25 = 4.25

Our Updated Model:
y = 201.25×x₁ + 17×x₂ + 4.25

Epoch 2: ==================================================================================

Row 1:

predicted_y = 30×201.25 + 2×17 + 4.25 = 6,420
error = 10,000 - 6,420 = 3,580 (still large, but smaller than 10,000)
Row 2:

predicted_y = 40×201.25 + 2×17 + 4.25 = 8,542
error = 20,000 - 8,542 = 11,458
Row 3:

predicted_y = 45×201.25 + 4×17 + 4.25 = 9,589.25
error = 25,000 - 9,589.25 = 15,410.75
Row 4:

predicted_y = 60×201.25 + 6×17 + 4.25 = 12,692
error = 30,000 - 12,692 = 17,308
New MSE:

MSE = (1/4) × [(3,580)² + (11,458)² + (15,410.75)² + (17,308)²]
= 951,353.25 (much smaller than the previous 506,250,000)

===========================================================================================

We continue updating w₁, w₂, and b through many iterations (e.g., 10,000-15,000 epochs using a Python loop) until we converge to our final model.
Final Model (after many iterations):

y = 566.9413×x₁ + 201.1208×x₂ - 4103.9108
Predictions for New Houses:
House 1 (30m², 3 rooms):

566.9413×30 + 201.1208×3 - 4103.9108 = 13,507.69
House 2 (50m², 5 rooms):

566.9413×50 + 201.1208×5 - 4103.9108 = 25,248.76

Note: Since we have very little training data, these predictions may not be highly accurate, but they demonstrate the linear regression process.
