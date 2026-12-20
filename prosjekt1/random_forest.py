import numpy as np
from decision_tree import DecisionTree
from decision_tree import most_common


class RandomForest:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        criterion: str = "entropy",
        max_features: None | str = "sqrt",
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.criterion = criterion
        self.max_features = max_features
        self.tree_storage = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Getting the bumebr of total features in X
        total_features = X.shape[0]

        for i in range(self.n_estimators):
            # Writing total_features twice here because the size of the subset is going to be the
            # same size as the original dataset. using replace = True as mentioned in the assignment.
            random_choice = np.random.choice(total_features, total_features, replace = True)
            # Storing the subsets
            X_subset, y_subset = X[random_choice], y[random_choice]

            # Making a tree based on the random subsets
            # Initializing tree
            tree = DecisionTree(
            max_depth = self.max_depth, 
            criterion = self.criterion, 
            max_features = self.max_features
            )
            # Making the tree 
            tree.fit(X_subset, y_subset)

            # storing the tree in my tree storage
            self.tree_storage.append(tree)


    def predict(self, X: np.ndarray) -> np.ndarray:

        # A list of predictions for each tree
        tree_predictions = []
    
        # going through each tree in tree_storage to predict them individualy and 
        # store the predctions in tree_predictions.
        for tree in self.tree_storage:
            predicted = tree.predict(X)
            tree_predictions.append(predicted)

        # Finding the majority vote
        # Turning tree predictions into an np.array and transposing it
        tree_predictions = np.array(tree_predictions).T

        # Finding the majority vote for each sample
        majority_vote = [most_common(row) for row in tree_predictions]

        return majority_vote
    

if __name__ == "__main__":
    # Test the RandomForest class on a synthetic dataset
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    seed = 0

    np.random.seed(seed)

    X, y = make_classification(
        n_samples=100, n_features=10, random_state=seed, n_classes=2
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=seed, shuffle=True
    )

    rf = RandomForest(
        n_estimators=20, max_depth=5, criterion="entropy", max_features="sqrt"
    )
    rf.fit(X_train, y_train)

    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}")
