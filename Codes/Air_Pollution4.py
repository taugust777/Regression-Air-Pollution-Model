#In iteration 3, it was seen that incorporating the random forest helped improve the model's results
#Thus far, no underlying characteristics of the data have been applied to the model (No EDA results)
#In iteration 4, the exponential distribution of PM2.5 concentration will be taken into account

#Make sure to import the required packages from the "Packages.py" script

#Load the data
data = pd.read_csv("Your_File_Path", delimiter = ",")

#_________________________________________________________________________________________________________________________________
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

#_________________________________________________________________________________________________________________________________
#Split the training and test data the same way as in previous iterations
x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#print(f"Training Sample: {len(x_train)}")
#print(f"Testing Sample: {len(x_test)}")

#Then create the pipeline

# First, create a base pipeline
base = Pipeline([("scaling", StandardScaler()), ("rf", RandomForestRegressor(random_state = 7))])

# Now create a transformed pipeline that incorporates log distributions to account for the exponential distribution
model_rf_log = TransformedTargetRegressor(regressor = base, func = np.log1p, inverse_func = np.expm1)

#Once again, create the parameter grid
parameter_grid_rf = [{"regressor__rf__max_depth": [12], "regressor__rf__n_estimators": [200],
    "regressor__rf__min_samples_leaf": [25]}]

k = 5
regressor_rf = GridSearchCV(estimator = model_rf_log, param_grid = parameter_grid_rf, cv = k, 
                            scoring = "neg_mean_squared_error")

#Then train
regressor_rf.fit(x_train, y_train)

y_predict_rf = regressor_rf.predict(x_test)

#_________________________________________________________________________________________________________________________________
#Now get the results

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
plot_regression_results(y_test, y_predict_rf, "Decision Tree Regressor: Iteration 4", ax = ax)

plt.show()
