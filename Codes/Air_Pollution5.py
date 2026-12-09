#Iteration 4 attempted to account for the underlying exponential distribution associated with the PM2.5 concentrations
#It was found that this did not benefit model prediction, and the method used appeared to hurt the model performance
#Therefore, this will not be accounted for
#In iteration 5, the non-numeric aspects of the data will be accounted for, specifically the date attribute

#Remember to import the required packages found in the "Packages.py" script

#Load the data
data = pd.read_csv("Your_File_Path", delimiter = ",")

#______________________________________________________________________________________________________________________________
#The date column is formatted by year, month, day, and then time
# Let's create a column for each of these and add them to the dataset and run the same analysis as in iteration 3

#Use pandas
#First convert the date column to datetime (rn it is a string)
data_dates = pd.to_datetime(data["date"])

data["date"] = data_dates


#Then write the columns in
data["year"] = data.date.dt.year.astype("Int64")
data["month"] = data.date.dt.month.astype("Int64")
data["day"] = data.date.dt.day.astype("Int64")
data["hour"] = data.date.dt.hour.astype("Int64")

#Then drop the OG date column

data = data.drop(columns = "date")
#Now there are four additional columns with time elements
#They are year, month, day, and hour of the day

#Can then look at the correlations like in the EDA with these new time variables

#Once again, make sure the wind direction is accounted for 
data = pd.get_dummies(data, columns = ["wind_dir"], dtype = "int", drop_first = False)

#correlations = data.corr()["pm25"].drop("pm25").sort_values()
#correlations.plot(kind = "barh", color = "darkorange", edgecolor = "black")
#plt.xlabel("Pearson correlation with PM25 Concentration")
#plt.title("Feature Correlations with PM25 Concentration")
#plt.axvline(0, color = "black")

#______________________________________________________________________________________________________________________________
#Then again identify the target and feature variables

x_values = data.drop(columns = ["pm25"])
y_values = data["pm25"]

#For incorporating the year, it would be better to split based by year so no mixing occurs
#Using the random split will also allow the model to rely on future hours, which will not be the case in real time forecasting
#Therefore,

train_mask = x_values["year"] < 2014
test_mask = x_values["year"] == 2014

x_train, y_train = x_values[train_mask], y_values[train_mask]
x_test, y_test = x_values[test_mask], y_values[test_mask]

#______________________________________________________________________________________________________________________________
#Then create the pipeline

model_rf = Pipeline([("scaling", StandardScaler()), ("rf", RandomForestRegressor(random_state = 7))])

#Create the parameter grid
# Already know that the best max depth is 12 and the best min_samples_leaf is 25
# Also, we will apply a parameter called "n_estimators" which tells how many trees to create
parameter_grid_rf = [{"rf__max_depth" : [12],
                      "rf__n_estimators" : [200],
                       "rf__min_samples_leaf" : [25]}]

k = 5
regressor_rf = GridSearchCV(estimator = model_rf, param_grid = parameter_grid_rf,
                             cv = k, scoring = "neg_mean_squared_error")

regressor_rf.fit(x_train, y_train)
print("Best RF parameters:")
print(regressor_rf.best_params_)

y_predict_rf = regressor_rf.predict(x_test)

#______________________________________________________________________________________________________________________________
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
plot_regression_results(y_test, y_predict_rf, "Decision Tree Regressor: Iteration 5", ax = ax)

plt.show()
