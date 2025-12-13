# K-Nearest Neighbors (KNN) – From Scratch Implementation

## Project Description

This project is a **from-scratch implementation of the K-Nearest Neighbors (KNN) algorithm**, built to deeply understand how the algorithm works internally without relying on machine learning libraries.

The project also includes a **comparison between the custom KNN implementation and sklearn’s built-in KNN**, using common evaluation metrics such as Accuracy, Precision, Recall, and F1 Score.

---

## What is KNN?

KNN (K-Nearest Neighbors) is an algorithm used to decide which class a new data point belongs to based on the classes of its nearest neighbors.

In my opinion, KNN is **not a traditional machine learning algorithm**, because:

* There is no training phase
* The model does not learn parameters or weights
* It only performs distance calculations between points

KNN relies more on **memory and computation** rather than learning.

---

## Example Explanation

To explain KNN clearly, we work on a small example with two features:

* Tumor Size
* Age

And one label:

* Status (Class)

---

## Training Data

| Tumor Size | Age | Status |
| ---------: | --: | -----: |
|          4 |  12 |      1 |
|          4 |  40 |      0 |
|          6 |  13 |      0 |
|          2 |  44 |      1 |
|          4 |  20 |      1 |
|          8 |  20 |      0 |

---

## New Data (Unlabeled)

| Tumor Size | Age | Status |
| ---------: | --: | :----: |
|          3 |  12 |   ??   |
|          5 |  40 |   ??   |
|          6 |  13 |   ??   |
|          2 |  44 |   ??   |

---

## Distance Formula

We use the Euclidean distance:

```
distance = sqrt((x1 - x2)² + (y1 - y2)²)
```

We choose:

* **K = 3**

---

## Classifying the First Point (3, 12)

### Calculated Distances

| Training Point | Status | Distance |
| -------------: | -----: | -------: |
|        (4, 12) |      1 |        1 |
|        (4, 40) |      0 |  28.0178 |
|        (6, 13) |      0 |  3.16227 |
|        (2, 44) |      1 |  32.0156 |
|        (4, 20) |      1 |  8.06225 |
|        (8, 20) |      0 |  9.43398 |

---

### Choosing the 3 Nearest Neighbors

| Distance | Class |
| -------: | ----: |
|        1 |     1 |
|  3.16227 |     0 |
|  8.06225 |     1 |

* Class 1 appears **2 times**
* Class 0 appears **1 time**

 The point **(3, 12)** belongs to **Class 1**

---

## Final Result (Partial)

| Tumor Size | Age | Status |
| ---------: | --: | -----: |
|          3 |  12 |      1 |
|          5 |  40 |     ?? |
|          6 |  13 |     ?? |
|          2 |  44 |     ?? |

(The same steps are applied to the remaining points.)

---

## Model Evaluation

The custom KNN model was evaluated and compared with sklearn’s `KNeighborsClassifier` using the **same data and K value**.

### Custom KNN Results

* **Accuracy**: 0.895
* **Precision**: 0.773
* **Recall**: 0.515
* **F1 Score**: 0.618

### Sklearn KNN Results

* **Accuracy**: 0.865
* **Precision**: 0.688
* **Recall**: 0.333
* **F1 Score**: 0.449

---

## Analysis and Comparison

* The custom implementation achieved **higher Recall and F1 Score**, which means it was better at detecting positive cases.
* This demonstrates a **correct and effective implementation** of the KNN algorithm.
* Differences may occur due to:

  * Voting strategy
  * Data distribution
  * No feature scaling
  * Evaluation done on the same dataset

 Note: Results are for educational purposes and not a final production evaluation.

---

## Conclusion

* KNN classifies data based on distance, not learning
* It is simple but powerful for small datasets
* Performance depends heavily on:

  * Choice of K
  * Distance metric
  * Feature scaling

This project demonstrates a full understanding of KNN by building it from scratch and validating it against a professional implementation.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn (for comparison only)

---


