# Amazon Bestselling Books: Genre & Rating Prediction

A machine learning project that analyzes Amazon's Top 50 bestselling books (2009-2019) and tests whether a book's genre and rating can be predicted from its price, review count and year.

## Problem
1. Can we predict whether a bestseller is **Fiction or Non-Fiction**?
2. Can we predict a bestseller's **user rating**?

## Dataset
Kaggle: *Amazon Top 50 Bestselling Books 2009-2019* (`bestsellers with categories.csv`).
Columns: Name, Author, User Rating, Reviews, Price, Year, Genre.
After removing books that appeared in multiple years, about 350 unique books remain.

## Method
1. **Cleaning:** renamed columns, removed repeat books (so the same book can't appear in both train and test sets), encoded genre as 0/1.
2. **EDA:** rating distribution, price by genre, reviews vs rating, books per year.
3. **Rating prediction (regression):** Linear Regression, Random Forest, Gradient Boosting. Evaluated with R², RMSE and 5-fold cross-validation.
4. **Genre prediction (classification):** Logistic Regression and Random Forest. Evaluated with accuracy, cross-validated accuracy, classification report and confusion matrix.
5. **Interpretation:** feature importance from the Random Forest.

## Results
| Task | Best model | Result |
|---|---|---|
| Predict genre | Random Forest | 76% test accuracy, CV accuracy: [add your number] |
| Predict rating | Linear Regression | R² ≈ 0.02 (no useful predictive power) |

**Key findings**
- Review count is the strongest predictor of genre. Fiction bestsellers tend to have far more reviews.
- Ratings are tightly clustered (mostly 4.4 to 4.9), and price, reviews and year do not predict them. Tree-based models overfit and scored below the baseline (negative R²).
- The test set is small (71 books), so accuracy figures are approximate.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to run
1. Clone this repo.
2. Open `Best_selling_books.ipynb` in Jupyter or Google Colab.
3. Make sure `bestsellers with categories.csv` is in the same folder, then run all cells.

## Future improvements
- Add text features from book titles (TF-IDF) to improve genre prediction.
- Try hyperparameter tuning with GridSearchCV.
- Use a larger dataset with more books and more features.
