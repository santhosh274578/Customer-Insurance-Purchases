# Customer Insurance Purchases - ML Classification Case Study

## Business Goal
Predict whether a customer will purchase insurance using only:
- Age
- EstimatedSalary

Target:
- `Purchased = 1` -> customer purchased insurance
- `Purchased = 0` -> customer did not purchase insurance

## Algorithms
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest

## Project workflow
1. Load and inspect the data
2. Check missing values and class distribution
3. Split into train/test data using stratification
4. Standardize features where required
5. Train baseline models
6. Tune hyperparameters using 5-fold cross-validation
7. Compare accuracy, precision, recall and F1-score
8. Generate graphs and confusion matrices
9. Select the best model
10. Test the requested age/salary scenarios
11. Run hypothesis/sensitivity tests
12. Save the final model

## Run
```bash
pip install -r requirements.txt
python main.py
```

Outputs are written to `outputs/`.

## Important interpretation note
The original dataset contains salaries from 15,000 to 150,000. The requested examples include salary 0 and values up to 100,000,000. Predictions for these out-of-range values are extrapolations and should not be treated as reliable business decisions without real training data covering those ranges.
