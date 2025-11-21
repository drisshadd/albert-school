# Energy Production by Region (2014-2024)

## Group Members

**HADDADI** Driss, **CAILLAUD** Jeremy and **RAJHI** Yanis

## Business Challenge

France is known for investing heavily into nuclear energy, **however**, some regions in France also invest in different types of energy such as wind, hydraulic, and thermal energies. We are here today trying to determine which type of energy is the most efficient depending on the period.

### User Story

As an investor, I need to do some market research and understand the challenges that each energy faces to be sure of my investment.

### Stakeholders

In this case, a stakeholder is anyone living in France and would be affected by a certain change in energy production.

### Goal & Business Use Case

The goal is to analyze each region's production performance based on the year and explain why the production flow changes along time. In addition, incorporate some machine learning and predict how these energies might change along the upcoming years to ease your mind on your investment.

The business use case of this project is to help better forecast for energy security. Given data of prior years, we want to predict what the total production of the upcoming years are, so we can see if underproducing or overproducing in advance.

### Constraint

A key challenge we're facing is that the prediction we're making is based on a perfect scenario where there aren't any outside factors that might affect the progress of energy production (such as: politics, war, virus outbreak...).

Another key challenge that we found, is that the values in each production column, is calculated by subtracting from the prior month. For example, if in a certain region there was lower nuclear production for a month than the month prior, then we would have a negative value (**and we found a couple of those**).

Moreover, we will also give you a breakdown of how **you** can replicate this process and apply it to your own dataset.

### Why this database and what's the point?

We chose this database because we are eager to find out about France's progress throughout the years in the different energy fields. Moreover, we also want to analyze which region produces the most and in which energy field along with a reason as to why.

The point of this project is to analyze the production of 6 energy types (Nuclear, Thermal, Hydraulic, Wind, Solar and Bioenergy) in the 13 distinct regions of France over the span of 10 years. Given this data, we want to see how the production of these energies fluctuate depending on the month and region.

## Dataset Description

Our dataset consists of 11 columns with 1716 rows. The columns are as follows:

- Mois
- Code INSEE région
- Région
- Production nucléaire (GWh)
- Production thermique (GWh)
- Production hydraulique (GWh)
- Production éolienne (GWh)
- Production solaire (GWh)
- Production bioénergies (GWh)
- Géo-shape région
- Géo-point région

There are 1716 rows starting from January 2014 all the way to December 2024, with the regions being:

- Centre-Val de Loire
- Bretagne
- Hauts-de-France
- Corse
- Grand Est
- Provence-Alpes-Côte d'Azur
- Nouvelle-Aquitaine
- Occitanie
- Normandie
- Bourgogne-Franche-Comté
- Auvergne-Rhône-Alpes
- Île-de-France
- Pays de la Loire

Each region has its corresponding Geo-shape and Geo-point.

## Step by Step instructions

### 1. Creation of file eda.ipynb

Go on your terminal and go to the directory you want then write "touch EDA.ipynb"

### 2. Importing the data

**Before starting make sure your kernel is on python version 3.13**

To start we need to import a couple of libraries that we will use later on, so we need to input and run the following code:

import pandas as pd \
import missingno as msno \
import seaborn as sns \
import maplotlib.pyplot as plt \
import numpy as np

Then we open the file with the following code:

df = pd.read_csv("production-regionale-mensuelle-filiere.csv", sep=";")

### 3. Data Observation

We want to run a few lines of code just to observe our data, starting with: **df.head()** which will show the first 5 lines of your dataset.

We then run **df.info()** which will show me the amount of columns I have and how many Non-null count I have. Non-null count is the amount of values that are not empty.

After seeing how many empty values I have, I run **msno.matrix(df)** which will output a matrix showing where my empty values are.

Finally, we run a **df.describe()** which will output the count, mean, standard deviation, minimum value and maximum value of all my columns. However, when we ran this, we saw that the minimum value in 2 of our columns were negative which is an anomaly.

These negative values are caused because of how the data was computed. The production value of an energy of a certain month is computed by subtracting it from the prior month which explains why we have negative values.

In August 2023, we found that the nuclear production in the Occitanie region was -49.5 GWh which is impossible. Why this happened is because onf of the nuclear power plants (Golfech I) was closed for the whole year for maintenance and Golfech II was closed from April to August for maintenance also.

Moreover, we also found that a couple of regions have negative values in the thermal production column ranging from April to October and the reason for that is because when temperatures rise, there is less need for electricity and when there's low demand, France typically goes for the cheapest porduction source which is usually **Nuclear**.

### 4. Data Cleaning

After realising that there were some missing values in the "Production nucléaire (GWh)" column and doing some research, we found out that some rows have missing values because there are no nuclear plants in the region. We found out there are 6 regions without nuclear plants and they are:

- Bretagne
- Bourgogne-Franche-Comté
- Île-de-France
- Corsica
- Pays de la Loire
- Provence-Alpes-Côte d'Azur

We proceeded by replacing the NaNs in our "Production nucléaire (GWh)" column by a 0 by using the code: **df.fillna(0, inplace=True)**.

**Now our data is clean! 😄**

### 5. Univariate Analysis

Now it's time to do some univariate analysis which examines one feature (column) at a time to properly understand what your data looks like.

Since, we had some 0s in our nuclear energy column, we decided to create a copy of our database and deleting the rows with 0s to get a better representation of our data.

We assign it to a variable: **df_nuc = df.dropna()**.\
Now our df_nuc has only 924 rows instead of 1716.

Then we do a boxplot to show each feature, we use these lines of codes (in different cells):

- sns.boxplot(data=df_nuc['Production nucléaire (GWh)'], showfliers=True, orient="v")

**As you can see in the code above, we used the database df_nuc and not df.** \
**Also we do orient="v" on all our boxplots so that they are vertical.**

- sns.boxplot(data=df['Production thermique (GWh)'], orient="v")
- sns.boxplot(data=df['Production hydraulique (GWh)'], orient="v")
- sns.boxplot(data=df['Production éolienne (GWh)'], orient="v")
- sns.boxplot(data=df['Production solaire (GWh)'], orient="v")
- sns.boxplot(data=df['Production bioénergies (GWh)'], orient="v")

### 6. Multivariate Analysis

1. We start the multivariate analysis by creating an area chart to see the difference between each energy production throughout the years.

We create a new column 'Year' where we input the year from the column 'Mois' and we use this code: **df['Year'] = df['Mois'].str[:4]**

We then group use a group by Year and plot the 'Year' column on the x-axis and on the y-axis we set each column of the type of energy as a y1, y2...

Then to plot it we do: **plt.stackplot(x, y1, y2, y3, y4, y5, y6, labels=['Nuclear', 'Thermal', 'Hydro', 'Wind', 'Solar', 'Bioenergy'], alpha=0.8, linewidth=0.3)**. Then set the legend, title, x and y axes. Then we do **plt.show()**

2. Next step in the multivariate analysis is creating a stacked bar chart to show the difference between each energy production in each region.

For this we need to use a group by again but this type it's for 'Région', then we set 'Région' on the x-axis and same as before, we need to set y1, y2...

For this chart, we need to call the group by called and locate the column of the energy wanted and doing **.values** to get its values.

Then we stack the y variables we created then set the legend, x and y axes and the title, then again we do **plt.show()**

3. Moving on, to have a better view of everything, we decided to plug all of this information on a map.

We start by taking the 'Géo-point région' column and split it at the ',' and set the first part as latitude and second part as longitude.

Then we have to import folium which is a library used to map geopoints. (You can use geopandas and scaly but we had issues on our end)

You gotta set a variable with a starting location using **folium.Map**, then we use **folium.Marker** and input the corresponding latitude and longitude for each location then choose what to write as a popup and **folium.Icon** to set the color (we chose the colors based on the charts done earlier) and an icon to represent your data (For example, for thermal energy we used the fire icon).

4. Furthermore, we want to have another view of all the energies along the year axis but we want to see them side by side instead of stacked

We set a variable where we plugged in a list of all our columns containing the production of energies.

We do a for loop to plot all the columns based on the group by year.

Then again, just like the area chart we set our x-axis as Years, x-axis as production in GWh, the title, and legend. Then finally we do a **plt.show()**

5. Finally, to have a better understanding of our data, we did a heatmap matrix to see the correlation between all the types of energy.

Then we use the same variable (the one containing the production of energies) from earlier.

We use **.corr()** of your list of columns then plug that variable in **sns.heatmap**, give it a title and again run **plt.show()**

As we can see there aren't any strong correlations as the highest is 0.47 between wind eneryg and thermal energy. This is due to the fact that for wind energy you need strong gusts of wind and thermal energy you need cold weather which go hand in hand.


### 7. Feature Engineering

1. We start by creating columns for month and quarter. We have the column "Mois" coming up in this format: YYYY-MM and when we create the new column "month", we only use the MM part.

2. For the "quarter" column we use this equation: **((df['month']-1)//3)+1** to know where each month is in which quarter.

3. We sum up all the columns of the energy sources and then store them in a new column called "production_total".

4. We run a for loop on the list of energy sources that we created, while creating new columns to show the percentage of the energy source in the total production.

    4.1 We take the name of the old column with energy sources, split it, and take the second part (for example: nucléaire) and plug in **part_** in front of it.

    4.2 To find the percentage from the total production, we divide it by the total production.

5. We use the method **get.dummies** to complete the empty columns (Fill them up with True or False)

6. Then we just drop the columns we don't need anymore which are:

- Mois
- Géo-point région
- Géo-shape région
- latitude
- longitude
- Code INSEE région

### 8. Saving the new modified csv file

Lastly, we need to save the new modified csv file and we use the following code: **df.to_csv("energy_production_final.csv", index=False)**

**And we are done for the feature engineering part! 😄**

## 9. Now we move on to the ML part

### 1. Start by creating your file

First of all, go to the directory that you are on in your terminal, and type the following: **touch main.py**

### 2. Importing

We start by importing all the necessary libraries such as:

- **train_test_split**
- **ColumnTransformer**
- **Pipeline**
- **RandomForestRegressor**
- **LineartRegression**
- **GradientBoostingRegressor**
- **KNeighborsRegressor** \
We chose these 4 models (you can use the same or other ones)
- **mean_squared_error**
- **mean_absolute_percentage_error**

### 3. Open the file

We know open the new file that we saved from **eda.ipynb** and we use: **df = pd.read_csv("energy_production_final.csv")**

### 4. Definitions & Separations

We have to do some defining, we start by defining the TARGET and in our case it was production_total. Then define our x and y values in this case y is the TARGET and x being all the other columns (27).

We then separate the dataset into training and testing with a test_size of 0.2 (20% of data) and random_state=42.

Then we separate the numerical and categorical columns. We put a code where if the type of the column is integer or float then its a numerical column and if its type is object or boolean then its a categorical column.

### 5. Preprocessing the pipeline

We now use the ColumnTransformer and set the transformers for numerical and categorical columns and use StandardScaler for numerical columns and OneHotEncoder for categorical columns and then **your preprocessing is done**

### 6. Establish a baseline model

We choose a model to start with and that becomes our baseline model, in our case we chose the Random Forest Regressor as our baseline model.

We create a pipeline (on one end the preprocessor that we established and on the other the regressor with 100 estimators).

### 7. Start the training

You start by doing a **.fit(X_train, y_train)**.

Then you do a **.predict(X_test)** and a **.predict(X_train)**.

Then we try to find the Test and Train R²'s by calling r2_score with **(y_test, .predict(X_test))** and **(y_train, .predict(X_train))** respectively.

Then we close it out by calculating the mean absolute percentage error of the model.

After looking at the output, if you are not happy with the results, you create a new model and redo the same steps but with the appropriate model name (In our case we did 4 models in total).

### 8. Comparison

At the end of all the model trainings, we decided to do a side by side comparison showing the different results of each model and then choosing a model to work with.

### 9. Predicting

We start by creating a variable where we group by the Years and the sum of total production per year (This turns our dataframe from 28 columns to 2 with 11 rows, 1 row per year).

Again, repeat the same steps as before with the preprocessor (Except this time you only have a numerical value which is year), then we create the pipeline with KNeighborsRegressor.

Then we add the value 2025 to our Year column. Then fit and predict.

### 10. Results

The final result we found for the total production of 2025 is: 510,917.515 GWh.

First of all, at first glance we can see that this is a drop of about 20,000 GWh from the prior year.

Moreover, if we look back at our business use case, we can see that we accomplished our goal by analysing our data and finding out what this year's total production might be and we can see that its a slight drop of 20,000 GWh. Based on if 2024 was underproducing or overproducing we can see if this drop is such a bad thing.

Furthermore, we can make a couple of assumptions:

- The value that we found is based on 11 years which isn't a lot of time to properly predict a correct outcome (459,825.763-562,009.267 when taking into a factor the percentage error).

- In addition in our analysis we saw that France mainly focuses on nuclear energy, so diversifying into other energy sources might not be such a bad idea.
