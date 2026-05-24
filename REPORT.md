# Analytical Insights Report: Machine Learning Pipeline Prototypes

## 1. Executive Summary
This report analyzes two baseline machine learning pipelines developed using scikit-learn: a binary classifier (Logistic Regression) detecting breast cancer malignancy and a continuous regressor (Ordinary Least Squares) predicting diabetes disease progression. All estimators are wrapped within standardized feature processing pipelines to enforce strict data isolation and prevent data leakage.

---

## 2. Binary Classification: Breast Cancer Detection

### Model Evaluation & Diagnostic Insights
The classification pipeline implements a `LogisticRegression` estimator initialized with standard regularisation ($C=1.0$) and a maximum of 1,000 solver iterations. Features are scaled using `StandardScaler`, and categorical indicators are handled via `OneHotEncoder`.

On the holdout test set (20% split, stratified), the model achieved the following performance metrics:
- **Accuracy**: 97.37% (55 out of 57 instances correctly predicted)
- **Precision (Benign)**: 95.95% (likelihood of actual benign status given a benign prediction)
- **Recall (Benign)**: 100.00% (proportion of true benign profiles successfully detected)
- **F1-Score (Benign)**: 97.93%

For medical triage, the **Recall for Malignant cases is 95.24%** (with 1 false negative). Minimizing false negatives is the primary goal in clinical diagnostic tools to avoid missing active malignant tumors.

### Feature Coefficients & Predictors
Because numerical features are scaled to mean-zero and unit-variance prior to model fitting, the magnitudes of the model's coefficients are directly comparable:
- **Primary Malignancy Drivers (Negative Coefficients)**: `worst area` (-1.02), `worst texture` (-0.97), and `worst radius` (-0.89) are the most dominant negative coefficients. As these values increase, the log-odds of a positive prediction (Benign, Class 1) drop dramatically, steering the classifier toward Malignant (Class 0).
- **Primary Benignity Drivers (Positive Coefficients)**: `worst smoothness` (+0.54) and `radius error` (+0.36) pull the model predictions towards the Benign class.
- **Categorical Control**: The coefficients for the dummy `region` columns (e.g. `region_North`, `region_South`) are near zero ($\approx 0.01$). This confirms that the L2 regularization penalizes uninformative predictors and maintains model stability.

---

## 3. Continuous Regression: Diabetes Progression Prediction

### Model Evaluation & Diagnostic Insights
The regression baseline utilizes a multi-variable `LinearRegression` model. The pipeline scales the 10 features to a standard normal distribution. Evaluation on the holdout test set shows:
- **Root Mean Squared Error (RMSE)**: 53.69
- **Mean Absolute Error (MAE)**: 42.79
- **Coefficient of Determination ($R^2$)**: 0.4727

An $R^2$ score of ~0.473 implies that linear relationships explain 47.3% of the variance in patient disease progression one year post-baseline. The remaining 52.7% represents unmodeled variance.

### Residual Analysis
The residuals ($y_{true} - y_{pred}$) plotted against predicted values exhibit a uniform, horizontal distribution centered around zero. This behavior indicates **homoscedasticity**, confirming that the variance of the residuals remains relatively constant across predicted magnitudes. No distinct funneling or polynomial curves are present, confirming that standard OLS assumptions (linearity and constant variance) hold, although the model suffers from high overall variance.

### Predictive Coefficients
- **BMI**: Has a coefficient of **+25.60**. A one standard deviation increase in BMI corresponds to a 25.6-unit surge in predicted disease progression.
- **s5 (Serum Triglycerides)**: Has a coefficient of **+40.15**, marking it as the strongest positive indicator of disease progression.
- **s1 (Total Serum Cholesterol)**: Exhibits a negative coefficient of **-36.21**, pointing to a strong inverse relationship in the multivariate context.

---

## 4. Architectural Conclusions
By standardizing operations into unified pipeline pipelines, we guarantee that all feature transformations (imputation strategies, scaling centers, and one-hot indices) are fit strictly on training data. This prevents data leakage (where information from the test dataset is inadvertently exposed during scaling), assuring robust generalization when deployed in the accompanying Streamlit web application.
