import numpy as np
from typing import Self

"""
This is a suggested template and you do not need to follow it. You can change any part of it to fit your needs.
There are some helper functions that might be useful to implement first.
At the end there is some test code that you can use to test your implementation on synthetic data by running this file.
"""

def count(y: np.ndarray) -> np.ndarray:
    """
    Count unique values in y and return the proportions of each class sorted by label in ascending order.
    Example:
        count(np.array([3, 0, 0, 1, 1, 1, 2, 2, 2, 2])) -> np.array([0.2, 0.3, 0.4, 0.1])
    """

    # takes in an array and returns a sorted array of each of the unique elements 
    # and how many times it appeares in the input array.
    values, counts = np.unique(y, return_counts=True)

    # calculates the proporsion of each class
    proportions = counts / counts.sum() 

    # since np.unique already sorts there is no reason to sort the proportions again.
    return proportions


def gini_index(y: np.ndarray) -> float:
    """
    Return the Gini Index of a given NumPy array y.
    The forumla for the Gini Index is 1 - sum(probs^2), where probs are the proportions of each class in y.
    Example:
        gini_index(np.array([1, 1, 2, 2, 3, 3, 4, 4])) -> 0.75
    """

    # Gets the proportions from the count function
    probs = count(y)
    
    # Calculates the Gini Index using the formula mentioned above
    gini_index = 1 - np.sum(probs ** 2)
     
    return gini_index


def entropy(y: np.ndarray) -> float:
    """
    Return the entropy of a given NumPy array y.
    """

    # Gets the proportions from the count function
    proportions = count(y)

    # Calculates the entropy using formula from slides from lecture 4 (decision trees)
    entropy_calc = -np.sum(proportions * np.log2(proportions))

    return entropy_calc


def split(x: np.ndarray, value: float) -> np.ndarray:
    """
    Return a boolean mask for the elements of x satisfying x <= value.
    Example:
        split(np.array([1, 2, 3, 4, 5, 2]), 3) -> np.array([True, True, True, False, False, True])
    """
    mask = x <= value
    return mask


def most_common(y: np.ndarray) -> int:
    """
    Return the most common element in y.
    Example:
        most_common(np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])) -> 4
    """
    # finds all the unique values and returns a count of how often each unique value appears
    unique, counts = np.unique(y, return_counts=True)
    # finds the most common unique value
    most_common_element = unique[np.argmax(counts)]
    return most_common_element


class Node:
    """
    A class to represent a node in a decision tree.
    If value != None, then it is a leaf node and predicts that value, otherwise it is an internal node (or root).
    The attribute feature is the index of the feature to split on, threshold is the value to split at,
    and left and right are the left and right child nodes.
    """

    def __init__(
        self,
        feature: int = 0,
        threshold: float = 0.0,
        left: int | Self | None = None,
        right: int | Self | None = None,
        value: int | None = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self) -> bool:
        # Return True iff the node is a leaf node
        return self.value is not None


class DecisionTree:
    def __init__(
        self,
        max_depth: int | None = None,
        criterion: str = "entropy",
        max_features: str = None
    ) -> None:
        self.root = None
        self.criterion = criterion
        self.max_depth = max_depth
        self.max_features = max_features


    def information_gain(
        self, 
        y: np.ndarray, 
        left_y: np.ndarray, 
        right_y: np.ndarray,
    ) -> float:
        # Uses either gini or entropy based on criterion
        if self.criterion == 'entropy':
            impurity_func = entropy
        if self.criterion == 'gini':
            impurity_func = gini_index

        # Calculate parent impurity
        parent_impurity = impurity_func(y)
        
        # Calculate impurities for left and right nodes
        n_total = len(y)
        n_left, n_right = len(left_y), len(right_y)
        left_impurity = impurity_func(left_y)
        right_impurity = impurity_func(right_y)

        # Calculate weighted impurity
        weighted_impurity = (n_left / n_total) * left_impurity + (n_right / n_total) * right_impurity

        # Return information gain

        infogain = parent_impurity - weighted_impurity
        return infogain


    def best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int, float]:

        best_feature = None
        best_threshold = None
        best_info = 0

        total_features = X.shape[1]

        if self.max_features is None:
            num_features = total_features        
        elif self.max_features == "sqrt":
            num_features = int(np.sqrt(total_features))
        elif self.max_features == "log2":
            num_features = int(np.log2(total_features))
        else:
            num_features = total_features

        selected_features = np.random.choice(total_features, num_features, replace=False)

        for feature in selected_features:
            # Avoid computing a threshold if there's only one unique value in the feature
            unique_values = np.unique(X[:, feature])
            if len(unique_values) <= 1:
                continue
            
            # Using the mean value as threshold
            threshold = np.mean(unique_values) 
            mask = split(X[:, feature], threshold)
            left_y, right_y = y[mask], y[~mask]

            # We ended up with issues in the code where you would get empty lists
            # here if one of the masks ends up being empty, we skip this iteration
            if len(left_y) == 0 or len(right_y) == 0:
                continue 
            
            gain = self.information_gain(y, left_y, right_y)
            
            if gain > best_info:
                best_info = gain
                best_feature = feature
                best_threshold = threshold

        # we use this statement so that our code dont crash if there are no best features ot thresholds
        if best_feature is None or best_threshold is None:
            return None, None

        return best_feature, best_threshold


    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:

        ######### BASE CASES #########
        # based on the hints given in the assignments text
        if len(np.unique(y)) == 1:
            return Node(value=y[0])

        if len(np.unique(X, axis=0)) == 1:
            return Node(value=most_common(y))

        if len(y) == 0 or (self.max_depth is not None and depth >= self.max_depth):
            return Node(value=most_common(y))

        feature, threshold = self.best_split(X, y)

        # We had to write this in incase we get None when doing best split
        if feature is None or threshold is None:
            return Node(value=most_common(y))
        
        ######## RECURSIVE CASE ########

        # Makes a mask where all the values that are under the threshold are True and the 
        # ones over are False
        mask = split(X[:, feature], threshold)

        # Splits the mask into left and right branches based on the masks boolean value
        left_X, right_X = X[mask], X[~mask]
        left_y, right_y = y[mask], y[~mask]

        # recursively builds the tree and adding one to depth so that we can keep count of 
        # how deep the tree is
        left_node = self.build_tree(left_X, left_y, depth + 1)
        right_node = self.build_tree(right_X, right_y, depth + 1)

        return Node(feature=feature, threshold=threshold, left=left_node, right=right_node)
        

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        """
        This functions learns a decision tree given (continuous) features X and (integer) labels y.
        """
        # initiates the building of the tree and roots it
        self.root = self.build_tree(X, y)


    def traverse_tree(
        self, x: np.ndarray, 
        node: Node
        ) -> int:

        # Traversing the tree to be able to use in the predict function

        # Checks if the node is a leaf if not there might be issues with the tree
        if node.is_leaf():
            return node.value

        # Traverses the left nodes
        if x[node.feature] <= node.threshold:
            return self.traverse_tree(x, node.left)
        
        # Traverses the right nodes
        else:
            return self.traverse_tree(x, node.right)


    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the class labels for each sample in X.
        """
        result = []
        for x in X:
            result.append(self.traverse_tree(x, self.root))
        return np.array(result)


if __name__ == "__main__":
    # Test the DecisionTree class on a synthetic dataset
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

    # Testing entropy
    # Expect the training accuracy to be 1.0 when max_depth=None
    rf = DecisionTree(max_depth=None, criterion="entropy")
    rf.fit(X_train, y_train)

    print("---------------Entropy test--------------")
    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}\n")

    # Testing gini index
    dt_gini = DecisionTree(max_depth=None, criterion="gini")
    dt_gini.fit(X_train, y_train)

    print("----------------Gini test----------------")
    print(f"Training accuracy: {accuracy_score(y_train, dt_gini.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, dt_gini.predict(X_val))}\n")

    # Test with max_features="sqrt"
    dt_sqrt = DecisionTree(max_depth=None, criterion="entropy", max_features="sqrt")
    dt_sqrt.fit(X_train, y_train)
    print("----------------sqrt test----------------")
    print(f"Training accuracy: {accuracy_score(y_train, dt_sqrt.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, dt_sqrt.predict(X_val))}\n")

    # Test with max_features="log2"
    dt_log2 = DecisionTree(max_depth=None, criterion="entropy", max_features="log2")
    dt_log2.fit(X_train, y_train)
    print("----------------log2 test----------------")
    print(f"Training accuracy: {accuracy_score(y_train, dt_log2.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, dt_log2.predict(X_val))}\n")
