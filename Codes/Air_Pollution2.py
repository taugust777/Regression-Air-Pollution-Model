#In iteration 1 of the air pollution model, the hyperparameters were manually selected
#This resulted in rather weak model performance, as it failed to predict concentration values greater than 200
#In iteration 2, this will be addressed by running a Grid Search to identify the best hyperparameters

#Make sure to load in the packages needed in the "Packages.py" script

#Load the data
data = pd.read_csv("Your_File_Path", delimiter = ",")

#_______________________________________________________________________________________________________________________________

#Now, identify the feature and target variables

numeric_data = data.drop(columns = ["date"])
numeric_data = pd.get_dummies(numeric_data, columns = ["wind_dir"], dtype = "int", drop_first = False)

x_values = numeric_data.drop(columns = ["pm25"])
y_values = numeric_data["pm25"]

#Just for in case, any rows that have missing values will be dropped
mask = x_values.notna().all(axis = 1) & y_values.notna()

x_values = x_values[mask].reset_index(drop = True)
y_values = y_values[mask].reset_index(drop = True)

#print(f"Dataset shape: {x_values.shape[0]} sample, {x_values.shape[1]} features")
#print(f"Target range: {y_values.min():.2f} - {y_values.max():.2f} micrograms / m^3")

#_______________________________________________________________________________________________________________________________
#Split the training and test data the same way as in iteration 1
x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#print(f"Training Sample: {len(x_train)}")
#print(f"Testing Sample: {len(x_test)}")

#_______________________________________________________________________________________________________________________________
#This is where the adjustment for the hyperparameters is made

#Before, we chose the hyperparameter values manually
#Problems arise with this method (mainly data breaches and trial and error)


#To fix this, use the grid search solution with cross-validation
#What this does is it defines a parameter grid where it lists all combinations to test
#It divides the training data into k folds and runs k models, scores each, and then averages them all
#It then uses the combination with the best average score and then tests on the holdout test set that hasn't been touched yet

#The scoring for the accuracy uses the negative mean squared error

model_tree = Pipeline([("scaling", StandardScaler()), ("tree", DecisionTreeRegressor())])

#In the grid search, specify all the hyperparameter values of interest, and it will test them all
#So, for the tree depth, specify a range from 2 to 16
    #2 may underfit, while 16 may overfit, so its gotta lie somewhere in between those

#Same for the leaf samples

#Then
parameter_grid = [{"tree__max_depth" : [2, 4, 7, 12, 16],
                  "tree__min_samples_leaf" : [1, 10, 25, 50, 100]}]

#Now perform cross-validation

#For the cross-validation, divide the training data into k parts
#Use 5 here

#For each k, train the model and average results across all k

#Again, use the negative mean squared error 

k = 5
regressor = GridSearchCV(estimator = model_tree, param_grid = parameter_grid,
                  cv = k, scoring = "neg_mean_squared_error")

#Then perform the grid search
regressor.fit(x_train, y_train)

#Print the best hyperparameters
print("Best parameters found:")
print(regressor.best_params_)
print()
print("Best estimator:")
print(regressor.best_estimator_)

y_predict = regressor.predict(x_test)

#_______________________________________________________________________________________________________________________________

def plot_regression_results(y_true, y_pred, model_name, ax):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    ax.scatter(y_true, y_pred, alpha = 0.6, edgecolors = "black", color = "darkorange")
    lims = [min(y_true.min(), y_pred.min()) - 0.5,
            max(y_true.max(), y_pred.max()) + 0.5]
    ax.plot(lims, lims, label = "Perfect Prediction Line", color = "black")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Observed PM25 Concentration")
    ax.set_ylabel("Predicted PM25 Concentration")
    ax.set_title(f"{model_name}\nMAE={mae:.2f} | RMSE={rmse:.2f} | R²={r2:.2f}")
    ax.legend()
    
    return mae, rmse, r2

fig, ax = plt.subplots(figsize = (8, 6))
plot_regression_results(y_test, y_predict, "Decision Tree Regressor: Iteration 2", ax = ax)

plt.show()
