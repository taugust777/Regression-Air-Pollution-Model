## Overview

The code in this model is part of a simple air pollution decision tree regressor model that was trained to better predict PM2.5 concentrations.  The data set used for this model is found in the "Datasets" folder in this repository.  

This repository contains the following python scripts:

1. Air_Pollution1.py
2. Air_Pollution2.py
3. Air_Pollution3.py
4. Air_Pollution4.py
5. Air_Pollution5.py
6. Packages.py

Each of these files corresponds to a different iteration of the model.  In each iteration, certain features of the model are adjusted.

The analysis is organized in the following manner:
1. First look at the variables and run Exploratory Data Analysis (EDA)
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



