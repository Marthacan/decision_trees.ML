Decision Tree Classification – Tennis Dataset
Overview

This experiment demonstrates how to build and visualize a Decision Tree classifier using the tennis.txt dataset.
The dataset contains 14 samples describing weather conditions and whether it is suitable to play tennis.

The workflow includes:

Reading and preprocessing categorical data

Training a decision tree using entropy

Visualizing the trained decision tree as a PDF file

Dataset Description

The tennis.txt dataset consists of weather-related attributes and a target label.

Typical attributes include:

Outlook

Temperature

Humidity

Wind

Play Tennis (target variable)

All features are categorical and must be converted to numerical form before training.

Dependencies

Ensure the following libraries are installed before running the code:

pip install pandas numpy scikit-learn pydotplus graphviz

Python Imports
import pandas as pd
import numpy as np
from sklearn import tree
import pydotplus


Note:
Graphviz must also be installed on your system and added to your system PATH for PDF generation to work correctly.

Functions Description
1. Create Decision Tree
def createTree(trainingData):
    data = trainingData.iloc[:, :-1]   # Feature matrix
    labels = trainingData.iloc[:, -1]  # Target labels
    trainedTree = tree.DecisionTreeClassifier(criterion="entropy")
    trainedTree.fit(data, labels)
    return trainedTree


Uses entropy as the splitting criterion.

Trains a decision tree classifier on the processed dataset.

2. Save Decision Tree as PDF
def showtree2pdf(trainedTree, finename):
    dot_data = tree.export_graphviz(trainedTree, out_file=None)
    graph = pydotplus.graph_from_dot_data(dot_data)
    graph.write_pdf(finename)


Converts the trained tree into Graphviz format.

Saves the visualized tree as a PDF file.

3. Vectorize Categorical Data
def data2vectoc(data):
    names = data.columns[:-1]
    for i in names:
        col = pd.Categorical(data[i])
        data[i] = col.codes
    return data


Converts categorical feature values into numerical codes.

Uses pd.Categorical().codes for encoding.

Running the Experiment
data = pd.read_table("./ML/tennis.txt", header=None, sep='\t')
trainingvec = data2vectoc(data)
decisionTree = createTree(trainingvec)
showtree2pdf(decisionTree, "tennis.pdf")

Steps Performed:

Load the dataset

Convert categorical data to numeric values

Train the decision tree classifier

Export and save the decision tree diagram

Output

A PDF file named tennis.pdf is generated.

The file contains a visual representation of the trained decision tree.

Notes

This implementation is suitable for educational and experimental purposes.

Feature encoding is done using simple categorical codes rather than one-hot encoding.

The dataset must be correctly formatted and tab-separated.
