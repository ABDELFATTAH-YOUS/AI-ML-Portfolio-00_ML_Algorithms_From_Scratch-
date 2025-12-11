Logistic Regression From Scratch

This project implements Logistic Regression from scratch using Python and NumPy, without relying on machine learning libraries.
The goal is to understand how logistic regression actually works internally, including:

Weight initialization

Sigmoid function

Forward propagation

Loss calculation

Gradient descent

Updating weights and bias

Making predictions

Evaluating model performance

After building the custom model, we compare its performance with Sklearn’s LogisticRegression.

Project Structure

logisticRegression → Custom implementation of logistic regression

train() → Trains the model using gradient descent

predict() → Predicts labels for new data

val() → Evaluates accuracy, precision, recall, and F1-score

sk_model → Sklearn logistic regression for comparison

How Training Works

The model trains using the following steps

Initialize weights and bias

For each epoch

Compute prediction using the sigmoid function

Calculate loss

Compute gradients

Update weights using gradient descent

Track accuracy, precision, recall, and F1-score

Evaluation Metrics

After training, both models are evaluated using:

Accuracy

Precision

Recall

F1 Score

These metrics help us understand how well each model performs.

Results (My Model vs Sklearn)
My Logistic Regression (Training)

Accuracy: 0.7696

Precision: 0.7678

Recall: 0.7741

F1 Score: 0.7709

Sklearn Logistic Regression (Training)

Accuracy: 0.7943

Precision: 0.8015

Recall: 0.7833

F1 Score: 0.7923

Conclusion

The custom logistic regression model performs close to the sklearn model.
While sklearn achieves slightly higher accuracy and F1-score, our from-scratch implementation still provides very good results.

This comparison shows:

We successfully implemented the logistic regression algorithm manually
Our model learns and predicts correctly
Sklearn is more optimized and faster, but the custom model helps understand the fundamentals deeply