## Overview

The code in this repository is part of a simple air pollution decision tree regressor model that was trained to better predict PM2.5 concentrations.  The dataset used for this model is found in the "Datasets" folder in this repository.  

This repository contains the following Python scripts in the "Codes" folder:

1. Air_Pollution1.py
2. Air_Pollution2.py
3. Air_Pollution3.py
4. Air_Pollution4.py
5. Air_Pollution5.py
6. Packages.py

Each of these files corresponds to a different iteration of the model.  In each iteration, certain features of the model are adjusted.

The analysis is organized in the following manner:
1. First, look at the variables and run Exploratory Data Analysis (EDA)
2. Train the model:
   - Decision tree family (with five iterations)
     - Iteration 1: manual selection of hyperparameters
     - Iteration 2: Grid Search technique
     - Iteration 3: ensemble run
     - Iteration 4: ensemble run with correction for exponential distribution
     - Iteration 5: ensemble run with dates/times incorporated

## Variables and EDA

For this project, air quality data in Beijing, China will be examined.  The data contains the following variables:

-	Date
-	Reported concentration of PM2.5
-	Dewpoint
-	Temperature
-	Pressure
-	Wind direction
-	Wind speed
-	Snow 
-	Rain

The goal of this machine learning activity is to create the best predictive air quality model.  This means that the target value, y, is the variable: “reported concentration of PM2.5.” Furthermore, the feature variables, or x, are:

-	Dewpoint
-	Temperature
-	Pressure
-	Wind direction
-	Wind speed
-	Snow 
-	Rain

Note that the date variable will not be used in the first couple of iterations.  Upon performing EDA, it is seen that the reported concentration of PM2.5 particles resembles an exponential distribution:

![EDA Distribution](/Figures/EDA_Distribution.png)

Furthermore, in the data itself, the “wind direction” variable was given in terms of non-numerical directions (for example, SE or NW).  This will introduce problems in the model’s performance capabilities.  The first approach to solve this problem is to assign wind direction based on degrees.  For example, a wind direction of North would be assigned 0 degrees, a wind direction of east would be assigned 90 degrees, a wind direction of south would be 180 degrees, and so on.  However, there are two problems with this paradigm.  The first is that the dataset contains wind directions labeled “CV,” which stands for calm wind conditions and therefore no wind direction is associated with it.  Under this degree-based paradigm for wind direction, there is no logical value that can be assigned to this “CV” direction.  For instance, assigning this “CV” value 0 would mean that it is the same direction as north.  The second issue is that the degree-based values complete the unit circle.  This means that north of 0 and north of 360 are identical.  This will impact the actual direction of the wind, especially when taking differences between different wind directions (if the wind direction is 359 degrees and the next direction is 1 degree, the model will think that those two values are 358 degrees apart when in reality, they are only 2 degrees apart).  To avoid having to develop some further kind of approach to get around these errors, a simpler approach is used through Boolean logic.  Upon utilizing Pandas' “get_dummies” function, all wind directions in the wind direction column can be identified and grouped into their own columns.  Then, if the wind is blowing in that direction, it gets a “1” for true, and if it is not blowing in that direction, it gets a “0” for false.  Upon applying this to the air pollution dataset, what was interesting is that only four wind directions were identified: NE, NW, SE, CV.  Examining the data further confirms this.  Therefore, four additional columns were added to the features, or x variable:
-	Dewpoint
-	Temperature
-	Pressure
-	Wind direction NE
-	Wind direction NW
-	Wind direction SE
-	Wind direction CV
-	Wind speed
-	Snow 
-	Rain

With this resolved, Pearson correlation statistics are used to examine the correlative relationships between each feature and the target variable (PM2.5 concentration):

![EDA Correlations](/Figures/EDA_Correlations.png)

The figure above indicates that the dewpoint has the strongest correlation to the PM2.5 concentration, followed closely by the calm wind and SE wind directions.  Furthermore, the wind speed, NW wind direction, and temperature demonstrate strong negative correlations with respect to the PM2.5 concentration.  When running the model, both the exponential distribution and correlative features of the data itself will be taken into account.

## Scoring the Model

The model will be scored based on three evaluation parameters.  The first is the mean absolute error, which is just the average error in micrograms per cubic meter of PM2.5 concentration.  The second is the root mean squared error, which measures the same thing as the mean absolute error, except it penalizes larger errors more heavily.  The last evaluation parameter is the coefficient of determination ($R^2$), which is a fraction of variance where 1 is perfect, and 0 is as good as predicting the mean.  Ideally, the coefficient of determination should be as close to 1 as possible, while the mean absolute error and root mean squared error should be as small as possible.  

## Iteration 1
For the decision tree family, iteration 1 will be run using a manual selection of the hyperparameters.  For this iteration, the value of max_depth within the decision tree is chosen to be 4.  This yields the following decision tree:

![Iteration 1 Output Tree](/Figures/Iteration1_Tree_Output.png)

Of note is that the model is starting the split using the variable dewpoint, which aligns with what was seen in the EDA (that dewpoint yields the highest correlation).  Further results are shown below:

![Iteration 1 Score](/Figures/AP_Tree_Score_Iteration1.png)

The first and most noticeable feature of these results is that the model is failing to predict any PM2.5 concentration above 200 micrograms per cubic meter.  For observed values in the 400, 500, and even 600s, the model's predicted value is capped at about 200.  This indicates that the hyperparameters that were manually selected did not allow the model to create enough branches (i.e., the model was too shallow).  In addition, the mean absolute error and root mean squared error scores were rather high, and the coefficient of determination was rather low.  However, these results will serve as a good baseline for future iterations of the model.

## Iteration 2
Iteration 1 served as the baseline for the model.  In iteration 1, the hyperparameters for the model were manually selected, which resulted in the decision tree being too shallow, and the model failed to accurately predict higher concentrations.  In iteration 2, a Grid Search will be applied in order to identify the best hyperparameters for the model.  What this does is define a parameter grid that lists all combinations to test.  It then divides the training data into k folds and runs k models, scores each, and then averages them all.  It then uses the combination with the best average score and then tests on the holdout test set that hasn’t been touched yet.  The scoring for accuracy uses the negative mean squared error.  In this Grid Search, a range of 2 to 16 will be specified for the tree max depth, as well as 0 to 100 for the minimum number of leaves.  Using this, it is found that the best hyperparameters for the model are a tree max depth of 12 and a minimum leaf sample of 25.  These are utilized in the model, and the results are shown below:

![Iteration 2 Score](/Figures/AP_Tree_Score_Iteration2.png)

By using Grid Search to identify the best hyperparameters, there is noticeable improvement over iteration 1.  The Grid Search provided a max tree depth of 12 (compared to 4) in iteration 1, which allowed the model to isolate more specific weather combinations.  Furthermore, the model is now predicting higher concentration values (which, again, can be attributed to the hyperparameters).  There was also noticeable improvement in all three parameters.  The mean absolute error dropped (from 55.97 to 49.95) as well as the root mean squared error (from 78.54 to 78.30).  Also, the coefficient of determination showed improvement, jumping up to 0.34.  To further improve model performance (before applying any of the EDA results), a random forest can be utilized, which will combine multiple decision trees to create a stronger predictor.

## Iteration 3
In iteration 2, there was noticeable improvement by using Grid Search to identify the best hyperparameters.  Iteration 3 will work to incorporate a random forest by combining multiple decision trees (creating an ensemble).  In the random forest, many decision trees will be trained.  It will work to decorrelate the trees by considering a random subset of features at each split.  It will then average the predictions of all the trees.  In this iteration, 200 trees will be trained.  The results for iteration 3 using the random forest are shown below:

![Iteration 3 Score](/Figures/AP_Tree_Score_Iteration3.png)

The model once again shows improvement in iteration 3 by incorporating a random forest with 200 trees.  Although the model still appears to be struggling with higher observed concentrations, the mean absolute error and root mean squared error continued to decrease from iteration 2.  Compared to iteration 2, the model is improving at predicting some of the lower observed concentration values.  The coefficient of determination also jumped to 0.38 in this iteration, indicating improvement.  The first three iterations have not incorporated any such results from the EDA.  By potentially incorporating some results from the EDA, further model improvement might be made.

## Iteration 4
In iterations 1-3, the model did not incorporate any of the EDA results.  Iteration 3 showed good results while incorporating the random forest.  An issue still exists, however, with the higher observed concentration values.  One such method to possibly improve this would be to account for the underlying distribution of the PM2.5 concentrations (its exponential distribution).  To do this, the target variable (PM2.5 concentrations) can be transformed by taking the log(1 + PM2.5 concentration).  This will help compress the right tail and stabilize the variance across low and high concentration regimes.  Applying all this provides the following iteration 4 results:

![Iteration 4 Score](/Figures/AP_Tree_Score_Iteration4.png)

The results here are surprising, as it seems applying the log method to account for the exponential distribution hurts the model performance and offers little improvement to higher concentration observations.  It appears that transforming each tree’s log mean back pulls the predictions downward, impacting overall model performance.  Therefore, the results from iteration 4 will not help improve model performance.  Other EDA characteristics may be able to be applied, however.

## Iteration 5
Iteration 4 demonstrated that accounting for the underlying exponential distribution did not seem to help the model's prediction of the PM2.5 concentrations.  Other EDA analyses can be applied, however.  In iteration 5, non-numeric variables will be added back into the analysis, specifically the date column that was dropped previously.  Doing this will allow for a time element to be incorporated into the model’s prediction.  This will build off of iteration 3.  In addition, instead of randomly splitting the test and training data 80-20 like previously, this iteration will split the test and training data by year (now that there is a year component).  The rationale for this is that the random split would allow the model to look at future hour values or even day and month values to make its prediction.  This would not be possible in real-time forecasting.  Upon adding the non-numeric columns to the data, the correlations demonstrate:

![EDA for Iteration 5](/Figures/Iteration5_EDA.png)

These results indicate that only the day and year columns appear to have a positive correlation with the PM2.5 concentrations, while the month and hour columns are negatively correlated.  Training the model results in:

![Iteration 5 Score](/Figures/AP_Tree_Score_Iteration5.png)

Significant improvement is seen here in this iteration compared to previous iterations.  The model still appears to be struggling with the higher observed concentrations.  However, the coefficient of determination has jumped to 0.47 (up from 0.38 in iteration 3).  In addition, the mean absolute error and root mean squared error also dropped.  These results indicate that incorporating time elements into the model allows it to identify further patterns (such as time-of-day and year patterns) and allows it to make much better predictions than based solely on the weather variables themselves.  To further improve the model, it would be worth considering running another Grid Search test.  The random forest was incorporated; however, the single decision tree hyperparameters were still utilized.  It might be worth investigating whether the random forest would need different hyperparameter values to create predictions.

## Future Ideas
1. Employ feature engineering to obtain stronger correlations among the variables in the dataset
2. Perform a Grid Search on the random forest to discern if better hyperparameters are required for the random forest
3. Consider a Support Vector Regression (SVR) or a Neural Network model for this dataset.  Compare whether results differ among the models

## Acknowledgements

Coding framework courtesy of Dr. Greg Blumberg (Millersville University - ESSC446)

