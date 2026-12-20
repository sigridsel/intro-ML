How to run the code:

Firstly ensure that the folder has all the necessary files. 
There should be two python files along with a jupyter notebook and the two datasets. 
After checking the presence of all the files, you can proceed to open the folder in a python enabled IDE of your choice, 
in our case, we chose to use VSCode. 

The jupyter notebook, ‘run_experiments’, has the executable code needed to run the entire algorithm and perform the 
analysis on the data in order to reproduce our results. 
However before you can run the code, please check that all the imported libraries are installed. 
This can be done by seeing if VSCode gives a highlighted line under the different imports. 
If you are missing some of the imports, the installation guides can be found on the homepage of each of the libraries.

You can now run the entire algorithm by clicking the ‘Run All’ button on the menu bar above in the notebook. 
This will ensure that all cells are being executed.

Please note that the notebook will take some time to execute.

Python libraries used:
NumPy (numpy)
Typing (typing)
scikit-learn:
    sklearn.tree.DecisionTreeClassifier
    sklearn.ensemble.RandomForestClassifier
    sklearn.model_selection.train_test_split
    sklearn.model_selection.KFold
    sklearn.metrics.confusion_matrix
    sklearn.metrics.ConfusionMatrixDisplay
    sklearn.metrics.accuracy_score
    sklearn.metrics.balanced_accuracy_score
    sklearn.metrics.f1_score
    sklearn.metrics.precision_score
    sklearn.metrics.recall_score
Matplotlib (matplotlib.pyplot)
itertools (itertools.product) 
Custom Modules:
    decision_tree.DecisionTree
    decision_tree.most_common
    random_forest.RandomForest

The decision tree class is implemented in `decision_tree.py` and the random forest class is implemented in `random_forest.py`.
and the data analysis is performed in run_experiments.ipynb.