# K-Nearest Neighbors (KNN) Algorithm

To day we will deal with K-Nearest Neighbors (KNN) algorithm.

## What is KNN?
KNN (K-Nearest Neighbors) is an algorithm to deside wich class that our new data or point belown.

For me this agorithm is not a ML algorithm because:
- there is no learn from the data
- just calculation the distens between the points

We will work on an example and explane in the same time.

---

## Data

### Training Data

| Tumor size | Age | Statue |
|------------|-----|--------|
| 4 | 12 | 1 |
| 4 | 40 | 0 |
| 6 | 13 | 0 |
| 2 | 44 | 1 |
| 4 | 20 | 1 |
| 8 | 20 | 0 |

---

## New data

| Tumor size | Age | Statue |
|------------|-----|--------|
| 3 | 12 | ?? |
| 5 | 40 | ?? |
| 6 | 13 | ?? |
| 2 | 44 | ?? |

---

## Distance equation

We will use:

sqrt((x1-x2)² + (y1-y2)²)


And our **K = 3**

---

## For first point (3, 12)

| Tumor size | Age | Statue | Distance |
|------------|-----|--------|----------|
|     4      | 12  | 1      | sqrt((4-3)²+(12-12)²) = 1       |
|     4      | 40  | 0      | sqrt((4-3)²+(12-40)²) = 28.0178 |
|     6      | 13  | 0      | sqrt((6-3)²+(12-13)²) = 3.16227 |
|     2      | 44  | 1      | sqrt((2-3)²+(12-44)²) = 32.0156 |
|     4      | 20  | 1      | sqrt((4-3)²+(12-20)²) = 8.06225 |
|     8      | 20  | 0      | sqrt((8-3)²+(12-20)²) = 9.43398 |

We take the near three points:
- (1 : 1)
- (3.16227 : 0)
- (8.06225 : 1)

We have **2 ones and 1 zero**, so our point belown to **class 1**.

---

## Result

| Tumor size | Age | Statue |
|------------|-----|--------|
|     3      | 12  |    1   |
|     5      | 40  |    ??  |
|     6      | 13  |    ??  |
|     2      | 44  |    ??  |


## For first point (5, 40)

| Tumor size | Age | Statue | Distance |
|------------|-----|--------|----------|
|     4      | 12  | 1      | sqrt((4-5)²+(40-12)²) = 28.0178 |
|     4      | 40  | 0      | sqrt((4-5)²+(40-40)²) = 1       |
|     6      | 13  | 0      | sqrt((6-5)²+(40-13)²) = 27.0185 |
|     2      | 44  | 1      | sqrt((2-5)²+(40-44)²) = 5       |
|     4      | 20  | 1      | sqrt((4-5)²+(40-20)²) = 20.0249 |
|     8      | 20  | 0      | sqrt((8-5)²+(40-20)²) = 20.2237 |

We take the near three points:
    • 1 → class 0
    • 5 → class 1
    • 20.0249→ class 1

We have **2 ones and 1 zero**, so our point belown to **class 1**.

---

## Result

| Tumor size | Age | Statue |
|------------|-----|--------|
|     3      | 12  |    1   |
|     5      | 40  |    1   |
|     6      | 13  |    ??  |
|     2      | 44  |    ??  |

(The same steps can be applied to the remaining points.)

Conclusion
    • KNN classifies data based on distance
    • It does not learn weights or parameters
    • Performance depends heavily on:
        ◦ Choice of K
        ◦ Distance metric
        ◦ Feature scaling
Despite its simplicity, KNN can be very effective for small datasets.