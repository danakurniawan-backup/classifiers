from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import AdaBoostClassifier
from matplotlib import colormaps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class Classifiers():

    df = pd.read_csv('input.csv')
    class_a = df[df['label']== 0]
    class_b = df[df['label']== 1]

    #scatter plot
    plt.figure()
    plt.scatter(class_a['A'], class_a['B'],marker='o',label='Class A')
    plt.scatter(class_b['A'], class_b['B'], marker='^', label='Class B')
    plt.show()


    def __init__(self,data):
        '''
        TODO: Write code to convert the given pandas dataframe into training and testing data
        # all the data should be nxd arrays where n is the number of samples and d is the dimension of the data
        # all the labels should be nx1 vectors with binary labels in each entry
        '''

        #split into 60% training and 40% testing
        train_set, test_set = train_test_split(data, test_size=0.4)

        self.training_data = train_set.drop('label', axis=1).to_numpy()
        self.training_labels = train_set['label'].to_numpy()
        self.testing_data = test_set.drop('label', axis=1).to_numpy()
        self.testing_labels = test_set['label'].to_numpy()
        self.outputs = []

    def test_clf(self, clf, classifier_name=''):
        # TODO: Fit the classifier and extrach the best score, training score and parameters
        pass
        # Use the following line to plot the results
        # self.plot(self.testing_data, clf.predict(self.testing_data),model=clf,classifier_name=name)

        if classifier_name == "NearestNeighbors":
          grid = {
            'n_neighbors': range(1, 20, 2),
            'leaf_size': range(5, 31, 5)
            }
        elif classifier_name == "LogisticRegression":
          grid = {
              'C': [0.1, 0.5, 1, 5, 10, 50, 100]
          }
        elif classifier_name == "DecisionTree":
          grid = {
            'max_depth': range(1, 51, 1),
            'min_samples_split': range(2, 11, 1)
          }
        elif classifier_name == "RandomForest":
          grid = {
            'max_depth': range(1, 6, 1),
            'min_samples_split': range(2, 11, 1)
          }
        elif classifier_name == "AdaBoost":
          grid = {
              'n_estimators': range(10, 79, 10)
          }

        #five fold cross validation
        grid_search = GridSearchCV(clf, grid, cv=5)

        #fit to training data, get hyperparameters
        grid_search.fit(self.training_data, self.training_labels)

        #get optimal parameters and accuracy
        optimal_param = grid_search.best_params_
        best_training_accuracy = grid_search.best_score_

        #top performing model
        top_model = grid_search.best_estimator_
        test_accuracy = top_model.score(self.testing_data, self.testing_labels)
        print ("Best training accuracy: ", best_training_accuracy)
        print ("Best test accuracy: ", test_accuracy)
        self.plot(self.testing_data, self.testing_labels, top_model, classifier_name)
        self.outputs.append(f"{classifier_name}, {best_training_accuracy}, {test_accuracy}")

    def classifyNearestNeighbors(self):
        # TODO: Write code to run a Nearest Neighbors classifie

        #create KNeighborsClassifier object
        knn = KNeighborsClassifier()
        self.test_clf(knn, 'NearestNeighbors')

    def classifyLogisticRegression(self):
        # TODO: Write code to run a Logistic Regression classifier

        #logistic regression object
        lr = LogisticRegression()
        self.test_clf(lr, 'LogisticRegression')

    def classifyDecisionTree(self):
        # TODO: Write code to run a Logistic Regression classifier

        #Decision Tree obj
        dt = DecisionTreeClassifier()
        self.test_clf(dt, 'DecisionTree')

    def classifyRandomForest(self):
        # TODO: Write code to run a Random Forest classifier
        rf = RandomForestClassifier()
        self.test_clf(rf, 'RandomForest')

    def classifyAdaBoost(self):
        # TODO: Write code to run a AdaBoost classifier
        ada = AdaBoostClassifier(algorithm="SAMME")
        self.test_clf(ada, 'AdaBoost')

    def plot(self, X, Y, model,classifier_name = ''):
        X1 = X[:, 0]
        X2 = X[:, 1]

        X1_min, X1_max = min(X1) - 0.5, max(X1) + 0.5
        X2_min, X2_max = min(X2) - 0.5, max(X2) + 0.5

        X1_inc = (X1_max - X1_min) / 200.
        X2_inc = (X2_max - X2_min) / 200.

        X1_surf = np.arange(X1_min, X1_max, X1_inc)
        X2_surf = np.arange(X2_min, X2_max, X2_inc)
        X1_surf, X2_surf = np.meshgrid(X1_surf, X2_surf)

        L_surf = model.predict(np.c_[X1_surf.ravel(), X2_surf.ravel()])
        L_surf = L_surf.reshape(X1_surf.shape)

        plt.title(classifier_name)
        plt.contourf(X1_surf, X2_surf, L_surf, cmap = plt.cm.coolwarm, zorder = 1)
        plt.scatter(X1, X2, s = 38, c = Y)

        plt.margins(0.0)
        # uncomment the following line to save images
        # plt.savefig(f'{classifier_name}.png')
        plt.show()


if __name__ == "__main__":
    df = pd.read_csv('input.csv')
    models = Classifiers(df)
    print('Classifying with NN...')
    models.classifyNearestNeighbors()
    print('Classifying with Logistic Regression...')
    models.classifyLogisticRegression()
    print('Classifying with Decision Tree...')
    models.classifyDecisionTree()
    print('Classifying with Random Forest...')
    models.classifyRandomForest()
    print('Classifying with AdaBoost...')
    models.classifyAdaBoost()

    with open("output.csv", "w") as f:
        print('Name, Best Training Score, Testing Score',file=f)
        for line in models.outputs:
            print(line, file=f)