# bank-marketing-subscription-prediction
Comparative Machine Learning Study for Bank Marketing Subscription Prediction
# Bank Marketing Subscription Prediction

## Project Overview
A comparative machine learning study investigating how effectively different classification algorithms can predict whether a bank customer will subscribe to a term deposit.
## 🚀 Live Demo

Try the interactive application:

[Bank Marketing Subscription Prediction](https://bank-marketing-subscription-prediction-wb7qyepyvfhkhmri4er8st.streamlit.app/)

## Research Question
How effectively can different machine learning algorithms predict customer subscription outcomes, and which model provides the best balance between predictive performance and generalisation?

## Dataset
- **Source:** UCI Machine Learning Repository
- **Dataset:** Bank Marketing
- **Records:** 45,211
- **Predictors:** 16
- **Target:** Subscription outcome (`yes` or `no`)

[UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank)

## Methodology
1. Data exploration and preprocessing.
2. Handling missing values and categorical variables.
3. Exploratory data analysis.
4. Training Logistic Regression, Decision Tree and Random Forest models.
5. Stratified cross-validation.
6. Randomised hyperparameter optimisation.
7. Model evaluation and error analysis.
8. Feature importance and classification threshold analysis.

The `duration` feature was excluded to avoid data leakage because it is only known after a marketing call has ended.

## Model Performance

| Model                | Accuracy      | Precision     | Recall     | F1 Score     | ROC-AUC    | PR-AUC |
|----------------------|---:-----------|---:-----------|---:--------|---:----------|---:--------|---:----|
| Tuned Random Forest  | 0.8488        | 0.3973        | 0.5652     | 0.4666       | 0.8015     | 0.4454 |
| Random Forest        | 0.8529        | 0.4010        | 0.5208     | 0.4531       | 0.7929     | 0.4343 |
| Logistic Regression  | 0.7629        | 0.2762        | 0.6333     | 0.3846       | 0.7739     | 0.4092 |
| Decision Tree        | 0.8384        | 0.3696        | 0.5397     | 0.4387       | 0.7514     | 0.3842 |

## Key Findings
- The tuned Random Forest achieved the highest ROC-AUC, PR-AUC and F1 score.
- Logistic Regression achieved the highest recall.
- Class imbalance remains an important challenge.
- Feature importance and error analysis highlighted differences in predictive performance across customer groups.

## Limitations
- The dataset is historical.
- Positive-class precision remains relatively low.
- External validation has not been conducted.
- Some exploratory analyses reused the test set and should be validated independently.

## Future Research
- Evaluate additional boosting algorithms.
- Investigate SHAP-based model interpretability.
- Conduct external validation.
- Explore improved class-imbalance strategies.
- Investigate fairness and threshold optimisation.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Author
**Nazmus Shakib Dorlov**  
MSc Artificial Intelligence, University of Kent
