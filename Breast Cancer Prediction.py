#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-10-06T15:45:43.151Z
"""

# # Breast Cancer Prediction


# **Breast Cancer Prediction** is a classification task aimed at predicting the diagnosis of a breast mass as either malignant or benign. The dataset used for this prediction consists of features computed from a digitized image of a fine needle aspirate (FNA) of the breast mass. These features describe various characteristics of the cell nuclei present in the image.
# 
# The dataset contains the following information for each instance:
# 
# 1. ID number: A unique identifier for each sample.
# 2. Diagnosis: The target variable indicating the diagnosis, where 'M' represents malignant and 'B' represents benign.
# 
# For each cell nucleus, ten real-valued features are computed, which are:
# 
# 1. Radius: The mean distance from the center to points on the perimeter of the nucleus.
# 2. Texture: The standard deviation of gray-scale values in the nucleus.
# 3. Perimeter: The perimeter of the nucleus.
# 4. Area: The area of the nucleus.
# 5. Smoothness: A measure of local variation in radius lengths.
# 6. Compactness: Computed as the square of the perimeter divided by the area minus 1.0.
# 7. Concavity: Describes the severity of concave portions of the nucleus contour.
# 8. Concave points: Represents the number of concave portions of the nucleus contour.
# 9. Symmetry: Measures the symmetry of the nucleus.
# 10. Fractal dimension: This feature approximates the "coastline" of the nucleus, using the concept of fractal geometry.
# 
# These features provide quantitative measurements that can be used to assess the characteristics of cell nuclei and aid in distinguishing between malignant and benign breast masses. By training a machine learning model on this dataset, it is possible to develop a predictive model that can assist in the early detection and diagnosis of breast cancer.


# importing the libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#importing the dataset
df = pd.read_csv('data.csv')
df.head()

# ## Data Preprocessing Part 1


# dropping unnecessary columns
df.drop(['Unnamed: 32','id'],axis=1,inplace=True)

#checking for the missing values
df.isnull().sum()

#checking the data types of the columns
df.dtypes

# checking the data description
df.describe()

# ## Exploratory Data Analysis


# coorelation between the columns diagnosis and the other columns
df.corr()['diagnosis'].sort_values()

# bar plot for the number of diagnosis
plt.figure(figsize=(5,5))
sns.barplot(x=df['diagnosis'].value_counts().index,y=df['diagnosis'].value_counts().values)


# create a heatmap to check the correlation
plt.figure(figsize=(20,20))
sns.heatmap(df.corr(),annot=True)

# ## Train Test Split


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(df.drop(['diagnosis'],axis=1),df['diagnosis'],test_size=0.3,random_state=42)

# ## Using Decision Tree Classifier


from sklearn.tree import DecisionTreeClassifier
dtree = DecisionTreeClassifier()
dtree.fit(X_train,y_train)

#predicting the diagnosis
y_pred = dtree.predict(X_test)

# ## Model Evaluation


# printing samples from predicted and actual values
print('Predicted values: ',y_pred[:10])
print('Actual values: ',y_test[:10])

# model evaluation 
print(dtree.score(X_test,y_test))


# ## Using logistic regression


from sklearn.linear_model import LogisticRegression
logmodel = LogisticRegression()
logmodel.fit(X_train,y_train)

yhat = logmodel.predict(X_test)

# ## Model Evaluation


# printing samples from predicted and actual values
print('Predicted values: ',yhat[:10])
print('Actual values: ',y_test[:10])

# model evaluation
print(logmodel.score(X_test,y_test))

# ## Conclusion


# From both the models we can see that the accuracy is 93.5% and 97% respectively. But we can see that the recall value for the logistic regression is 97% which is better than the decision tree classifier. So we can say that the logistic regression is better than the decision tree classifier.