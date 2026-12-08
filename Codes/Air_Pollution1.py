#This will be the first iteration run of the air pollution model to predict PM2.5 concentration

#Make sure to load the packages from the packages.py script

#___________________________________________________________________________________________________________________________________
#First, load the data in
#This dataset is air quality data looking at the PM particles 

data = pd.read_csv("Your_File_Path", delimiter = ",")

#So, in this dataset, the columns are:

    #1. date (this is not a predictive value)
    #2. reported concentration of PM25 (THIS IS THE TARGET)
    #3. dew point
    #4. temperature
    #5. pressure
    #6. wind direction
    #7. wind speed
    #8. snow
    #9. rain

#___________________________________________________________________________________________________________________________________
#Next, perform the EDA
#Want to understand the distribution of the target variable (in this case, that is the column labeled "pm25")

#The code below creates a histogram for the target variable (output shown in "EDA_Distribution.png")
#plt.hist(data["pm25"], bins = 50, color = "darkorange", edgecolor = "black")
#plt.xlabel("PM25 Concentration")
#plt.ylabel("Count")
#plt.title("Distribution of PM25 Concentrations")


#Another plot can look at the correlations between each variable and the PM25 concentrations
#The one variable we want to drop is the date column as it is non-numeric

numeric_data = data.drop(columns = ["date"])

#Also, the wind direction is non-numeric
#An issue is that it won't know what to do with the "NE" entry or "SW" entry in the data
#Furthermore, there is a "CV" label, which means calm and variable winds
#Therefore, you can't just assign degree values to the wind cause north would be 0, but then this CV label would make no sense
#So, use binary operators to solve this
#Basically, create columns for each wind direction and if it is blowing in that direction, put a 1, and if it is not, put a 0

#Use pd.get_dummies(), which looks for unique labels in this wind direction column and assigns boolean values to each and 
#makes it its own new column

numeric_data = pd.get_dummies(numeric_data, columns = ["wind_dir"], dtype = "int", drop_first = False)

#Now we have numeric values associated with each wind direction
#Interestingly, there are only four directions here: NE, NW, SE, CV

#Each direction contains a 1 if it is True and a 0 if it is False

#Now can create a correlation plot for each of the variables

#correlations = numeric_data.corr()["pm25"].drop("pm25").sort_values()
#correlations.plot(kind = "barh", color = "darkorange", edgecolor = "black")
#plt.xlabel("Pearson correlation with PM25 Concentration")
#plt.title("Feature Correlations with PM25 Concentration")
#plt.axvline(0, color = "black")


#___________________________________________________________________________________________________________________________________
#Next step is to prepare the feature and target variables

#For this, the features are the input variables
#These are the different atmospheric measurements
#So, 
    #dewpoint
    #temperature
    #pressure
    #wind direction NE
    #wind direction NW
    #wind direction SE
    #wind direction CV
    #windspeed
    #snow
    #rain

#The target is the outcome tryna predict, so in this case that is the PM25 concentrations

#So, what is going on here is that the predictors need to be separated from the target
#So, make an x_values variable and a y_values variable

#Basically, in the x_values keep all the atmospheric variables, but drop the date (which already did) and drop the "pm25" variable
#Then in the y_values write in the pm25 variable

x_values = numeric_data.drop(columns = ["pm25"])
y_values = numeric_data["pm25"]

#Just for in case, any rows that have missing values will be dropped
mask = x_values.notna().all(axis = 1) & y_values.notna()

x_values = x_values[mask].reset_index(drop = True)
y_values = y_values[mask].reset_index(drop = True)

#Then can look at how many features we got and also the range of our target variable (which is again pm25 concentration)
#print(f"Dataset shape: {x_values.shape[0]} sample, {x_values.shape[1]} features")
#print(f"Target range: {y_values.min():.2f} - {y_values.max():.2f} micrograms / m^3")


#___________________________________________________________________________________________________________________________________
#Gotta split the data into the training data and the testing data

#The training data is what fits the model and learns the patterns
#The testing data is what is compared to

#Go with the standard 80 percent testing data and 20 percent training data for this here

x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)
#Note that random_state ensures the same test points every model run

#print(f"Training Sample: {len(x_train)}")
#print(f"Testing Sample: {len(x_test)}")

#Pipelines help prevent data leakage

#The pipelines here are the decision tree regressor 

#The decision tree regressor basically takes the feature space and splits it into regions and then predicts the mean target 
#value in each region

#The hyperparameters for this pipeline will be specified first and then later computed using Grid Search
#So,
    #The tree max depth is going to be 4 (i.e., the tree depth can be no greater than 4 - limits the overfitting)
    

model_tree = Pipeline(steps = [("scaling", StandardScaler()), ("tree", DecisionTreeRegressor(max_depth = 4))])

#Now can actually train using the .fit() method

#Note that only x_train and y_train are being used here for this training
#The model will have no knowledge of the test data (x_test, y_test)

#So, 

model_tree.fit(x_train, y_train)

#___________________________________________________________________________________________________________________________________
#Can interpret the results from the decision tree in the model:
#feature_names = list(x_train.columns)
#text_tree = export_text(model_tree["tree"], feature_names = feature_names)
#print(text_tree)

#Can also get the visual form
#fig, ax = plt.subplots(figsize = (14, 6))
#plot_tree(model_tree["tree"], feature_names = x_train.columns, ax = ax, fontsize = 3, filled = True)
#plt.show()

#___________________________________________________________________________________________________________________________________
#Now that the model is trained, apply predictions on the test set

y_predict_tree = model_tree.predict(x_test)

#___________________________________________________________________________________________________________________________________
#To evaluate the performance, use 
    #mean absolute error
    #root mean squared error
    #coefficient of determination

#The mean absolute error is just the average error in micrograms/m^3 of pm25
#The root mean squared error also gives the average error in micrograms/m^3 of pm25, but the squared term penalizes larger errors 
#more heavily
#The coefficient of determination is a fraction of variance where 1 is perfect, and 0 is as good as predicting the mean

#To plot, use the method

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
plot_regression_results(y_test, y_predict_tree, "Decision Tree Regressor: Iteration 1", ax = ax)

plt.show()
