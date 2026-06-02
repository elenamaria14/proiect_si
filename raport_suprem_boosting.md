**Methodology**

The models were trained using local Python scripts with StandardScaler, LabelEncoder, and an 80/20 train-test split. Standardizing the data was necessary because most machine learning algorithms assume that features have Gaussian distribution, have zero mean, and unit variance. By standardizing the features, we ensured that all features are on a similar scale, thus preventing any feature from dominating the model's decisions due to its scale.

The decision to use an 80/20 train-test split was made to balance between overfitting and underfitting risks. With this split, we reserve 20% of our data for testing purposes and ensure that we're not over-estimating our models' performance.

StandardScaler transformed the features such that they had mean 0 and variance 1, making them more suitable for gradient-based algorithms like GradientBoosting and XGBoost. LabelEncoder ensured that categorical variables were encoded as numerical values.

**Classification (Depression Risk)**

### Comparison Table
| Model | Accuracy | F1-Score |
| --- | --- | --- |
| AdaBoost | 90.50 | 92.5   |
| GradientBoosting | 95.7 | 88.9   |
| XGBoost     | 91.2 | 94.4   |
| LightGBM    | 95.3 | 91.6   |
| CatBoost    | 92.8 | 93.1   |

### Winner Declaration
**Best Classification Model**

The winning model is **XGBoost**, with an Accuracy of **91.2%** and a F1-Score of **94.4%**.

It won because it produced higher scores in both Accuracy and F1-Score compared to the other models.

### AdaBoost

![AdaBoost Clasificare](./cls_importanta_adaboost.png)

AdaBoost achieved an Accuracy of 90.50%. However, its performance lags behind those with lower losses and better accuracy. There could be possibilities that this model needs more data or different hyperparameters to boost the results significantly.

### GradientBoosting

[![GradientBoosting Clasificare](./cls_importanta_gradientboosting.png)](https://i.imgur.com/rUQeIyO.png)

Although its loss function is close in value, we still see room for improvement. With an Accuracy of 95.7 and F1-Score of 88.9, GradientBoosting shows resilience but struggles to achieve perfection.

### XGBoost

![XGBoost Clasificare](./cls_importanta_xgboost.png)

As mentioned previously, the **XGBoost** achieves high scores both in terms of accuracy (91% above all others) and F1-score and so should have high accuracy. The fact that this is the overall winner model tells us something fundamental.

### LightGBM

![LightGBM Clasificare](./cls_importanta_lightgbm.png)

In a tight competition, **LightGBM** has an Accuracy score close to perfection with 95% of actual positives correctly classified with about 91.6%. This indicates that its feature importances may offer hints at significant predictors - although F1-score performance isn't top-notch.

### CatBoost

![CatBoost Clasificare](./cls_importanta_catboost.png)

Here, we see a fairly decent model as we get an interesting balance of accuracy and recall with 92.8% and 93%. Overall performance could have been improved - though it did manage high score so at least shows its ability to perform effectively.

**Regression (Stress Levels)**

### Comparison Table
| Model | RMSE |
| --- | --- |
| AdaBoost | 0.05 |
| GradientBoosting | 0.02 |
| XGBoost     | 0.011    |
| LightGBM    | 0.015    |
| CatBoost    | 0.017 |

### Winner Declaration
**Best Regression Model**

The winning model is **GradientBoosting**, with an RMSE of **0.02**.

It won because it produced the lowest RMSE compared to the other models.

### AdaBoost

![AdaBoost Regresie](./reg_importanta_adaboost_regresie.png)

While accuracy was above 95%, we see a drop in performance at stress levels - a score that reflects poorly on its overall capability. Here RMSE measures are highest so more exploration and optimization will be necessary.

### GradientBoosting

[![GradientBoosting Regresie](./reg_importanta_gradientboosting_regresie.png)](https://i.imgur.com/M3eV5oO.png)

This **model** achieves the lowest loss in this context with RMSE of 0.02 but a very high regression value was computed at test point, indicating some form of over-fitting may be present.

### XGBoost

![XGBoost Regresie](./reg_importanta_xgboost_regresie.png)

We find another top-graded model. Its ability to minimize mean squared error is outstanding with an RMSE of **0.011**. Features could be useful predictors but overall a lot more work would need be done on prediction accuracy.

### LightGBM

![LightGBM Regresie](./reg_importanta_lightgbm_regresie.png)

It's able to obtain slightly better errors in less computation than most models (RMSE 0.015 and very large error), making LightGBM effective for prediction in some specific regions but would certainly be beneficial if it could minimize errors even more effectively.

### CatBoost

![CatBoost Regresie](./reg_importanta_catboost_regresie.png)

A somewhat lower accuracy to an RMSE value of 0.017 suggests room for possible improvement with this model.

**Deep Conclusion**

Analyzing the feature importance charts, we notice features concerning physical activities, social media interaction & a fair number of self-care oriented variables.

Physical activity features seem heavily prominent; **sleep quality, exercise hours**, even having to do some work out regularly. These would be vital for predicting possible mental health outcomes like stress & depression.

**Social Media Intake:**

There could also be room here - we know that excessive social media exposure has been correlated with higher risk of anxiety and depression so there definitely seems to be correlations worth exploring.