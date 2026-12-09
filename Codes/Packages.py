#These are the packages used in the iterations
#SVR and PCA are loaded in as well for exploratory purposes, but are not used in the 5 iterations here
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline


from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.svm import SVR


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

from sklearn.compose import TransformedTargetRegressor
