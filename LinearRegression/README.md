# Linear Regression From Scratch + Comparison With Sklearn

This project demonstrates a full manual implementation of **Linear Regression**
using only NumPy — without using any machine learning libraries such as sklearn
for training. The goal was to build the model purely from scratch and then make
its results as close as possible to the official sklearn implementation.

After tuning the Learning Rate to 0.1 and training for 10000 epochs  
the model successfully converged and achieved nearly identical performance to
sklearn.LinearRegression.

---

# Project Goal

The main purpose of this project was:

Build a Linear Regression model manually from zero  
Train it using gradient descent (full batch)  
Compare the results with the official sklearn model  
Try to reach the same accuracy as sklearn

The goal was accomplished successfully.



# Training Configuration

| Parameter      | Value                 |
|----------------|-----------------------|
| Epochs         | 10000                 |
| Learning Rate  | 0.1                   |
| Optimization   | Gradient Descent      |
| Scaling Method | Min-Max Normalization |



# Results

After training, the results were almost exactly identical to the sklearn model.



====== My MODEL RESULTS ======
MSE = 0.011583119423268139
RMSE = 0.10762490150178136
MAE = 0.07467643821163165

====== SKLEARN MODEL RESULTS ======
MSE = 0.011570397989988475
RMSE = 0.10756578447623795
MAE = 0.07412790104850776




The difference between models is extremely small — meaning the manual implementation successfully matched sklearn nearly perfectly



# Future Improvements

 Add L1/L2 Regularization  
 Add Mini-Batch and Stochastic Gradient Descent  
 Add visualization of training loss per epoch  
 Convert model into reusable Python package  



coding with love  YOUS

