import numpy as np
from collections import Counter


def entropy(y):
    """Calculate entropy of a label array."""
    proportions = np.bincount(y) / len(y)
    return -np.sum([p * np.log2(p + 1e-10) for p in proportions if p > 0])


def gini_index(y):
    """Calculate Gini index of a label array."""
    proportions = np.bincount(y) / len(y)
    return 1 - np.sum([p ** 2 for p in proportions])


def accuracy_score(y_true, y_pred):
    """Calculate accuracy score."""
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, average='binary'):
    """Calculate precision score."""
    classes = np.unique(y_true)
    
    if average == 'binary' and len(classes) == 2:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0
    else:
        precisions = []
        for c in classes:
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        return np.mean(precisions)


def recall_score(y_true, y_pred, average='binary'):
    """Calculate recall score."""
    classes = np.unique(y_true)
    
    if average == 'binary' and len(classes) == 2:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    else:
        recalls = []
        for c in classes:
            tp = np.sum((y_true == c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))
            recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        return np.mean(recalls)


def f1_score(y_true, y_pred, average='binary'):
    """Calculate F1 score."""
    precision = precision_score(y_true, y_pred, average)
    recall = recall_score(y_true, y_pred, average)
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def confusion_matrix(y_true, y_pred):
    """Calculate confusion matrix."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    for i, true_class in enumerate(classes):
        for j, pred_class in enumerate(classes):
            matrix[i, j] = np.sum((y_true == true_class) & (y_pred == pred_class))
    
    return matrix


class Node:
    """
    Node class for decision tree.
    """
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, impurity=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.impurity = impurity


class DecisionTreeClassifier:
    """
    Decision Tree Classifier from scratch.
    """
    
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, 
                 max_features=None, criterion='gini', random_state=None):
        """
        max_depth: maximum depth of tree
        min_samples_split: minimum samples required to split a node
        min_samples_leaf: minimum samples required at a leaf node
        max_features: number of features to consider for best split
        criterion: 'gini' or 'entropy' for impurity measure
        random_state: random seed for reproducibility
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.random_state = random_state
        self.root = None
        self.n_classes_ = None
        self.n_features_ = None
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def fit(self, X, y):
        """Train the decision tree."""
        X = np.array(X)
        y = np.array(y).flatten()
        
        self.n_classes_ = len(np.unique(y))
        self.n_features_ = X.shape[1]
        
        if self.max_features is None:
            self.max_features = self.n_features_
        elif self.max_features == 'sqrt':
            self.max_features = int(np.sqrt(self.n_features_))
        elif self.max_features == 'log2':
            self.max_features = int(np.log2(self.n_features_))
        else:
            self.max_features = min(self.max_features, self.n_features_)
        
        self.root = self._grow_tree(X, y, depth=0)
    
    def _calculate_impurity(self, y):
        """Calculate impurity based on criterion."""
        if self.criterion == 'entropy':
            return entropy(y)
        else:
            return gini_index(y)
    
    def _grow_tree(self, X, y, depth):
        """Recursively grow the decision tree."""
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_labels == 1 or \
           n_samples < self.min_samples_split:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, impurity=self._calculate_impurity(y))
        
        feature_indices = np.random.choice(n_features, self.max_features, replace=False)
        best_feature, best_threshold = self._best_split(X, y, feature_indices)
        
        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, impurity=self._calculate_impurity(y))
        
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = X[:, best_feature] > best_threshold
        
        if np.sum(left_indices) < self.min_samples_leaf or \
           np.sum(right_indices) < self.min_samples_leaf:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, impurity=self._calculate_impurity(y))
        
        left = self._grow_tree(X[left_indices], y[left_indices], depth + 1)
        right = self._grow_tree(X[right_indices], y[right_indices], depth + 1)
        
        return Node(feature=best_feature, threshold=best_threshold, 
                   left=left, right=right, impurity=self._calculate_impurity(y))
    
    def _best_split(self, X, y, feature_indices):
        """Find the best split for a node."""
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        for feature_idx in feature_indices:
            X_column = X[:, feature_idx]
            thresholds = np.unique(X_column)
            
            for threshold in thresholds:
                gain = self._information_gain(y, X_column, threshold)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    def _information_gain(self, y, X_column, threshold):
        """Calculate information gain from a split."""
        parent_impurity = self._calculate_impurity(y)
        
        left_indices = X_column <= threshold
        right_indices = X_column > threshold
        
        if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
            return 0
        
        n = len(y)
        n_left, n_right = np.sum(left_indices), np.sum(right_indices)
        impurity_left = self._calculate_impurity(y[left_indices])
        impurity_right = self._calculate_impurity(y[right_indices])
        child_impurity = (n_left / n) * impurity_left + (n_right / n) * impurity_right
        
        return parent_impurity - child_impurity
    
    def _most_common_label(self, y):
        """Return most common class label."""
        counter = Counter(y)
        return counter.most_common(1)[0][0]
    
    def predict(self, X):
        """Predict class labels for samples in X."""
        X = np.array(X)
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    def _traverse_tree(self, x, node):
        """Traverse tree to make prediction for a single sample."""
        if node.value is not None:
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)
    
    def get_depth(self):
        """Get the depth of the tree."""
        return self._get_node_depth(self.root)
    
    def _get_node_depth(self, node):
        """Recursively calculate tree depth."""
        if node is None or node.value is not None:
            return 0
        return 1 + max(self._get_node_depth(node.left), self._get_node_depth(node.right))
    
    def get_n_leaves(self):
        """Get the number of leaves in the tree."""
        return self._count_leaves(self.root)
    
    def _count_leaves(self, node):
        """Recursively count leaf nodes."""
        if node is None:
            return 0
        if node.value is not None:
            return 1
        return self._count_leaves(node.left) + self._count_leaves(node.right)


class RandomForestClassifier:
    """
    Random Forest Classifier from scratch.
    Ensemble of decision trees using bagging and feature randomness.
    """
    
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features='sqrt', criterion='gini',
                 bootstrap=True, random_state=None, n_jobs=1):
        """
        n_estimators: number of trees in the forest
        max_depth: maximum depth of each tree
        min_samples_split: minimum samples to split a node
        min_samples_leaf: minimum samples at leaf node
        max_features: number of features for best split ('sqrt', 'log2', int, or None)
        criterion: 'gini' or 'entropy'
        bootstrap: whether to use bootstrap samples
        random_state: random seed
        n_jobs: not used (for compatibility)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.trees = []
        self.n_classes_ = None
        self.n_features_ = None
        self.feature_importances_ = None
    
    def fit(self, X, y, verbose=False):
        """Train the random forest."""
        X = np.array(X)
        y = np.array(y).flatten()
        
        self.n_classes_ = len(np.unique(y))
        self.n_features_ = X.shape[1]
        self.trees = []
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        for i in range(self.n_estimators):
            tree_seed = None if self.random_state is None else self.random_state + i
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                criterion=self.criterion,
                random_state=tree_seed
            )
            
            if self.bootstrap:
                indices = np.random.choice(len(X), len(X), replace=True)
                X_sample = X[indices]
                y_sample = y[indices]
            else:
                X_sample = X
                y_sample = y
            
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"Trained {i + 1}/{self.n_estimators} trees")
        
        self._calculate_feature_importances()
    
    def _calculate_feature_importances(self):
        """Calculate feature importances based on usage in trees."""
        importances = np.zeros(self.n_features_)
        
        for tree in self.trees:
            self._traverse_for_importance(tree.root, importances)
        
        if np.sum(importances) > 0:
            importances = importances / np.sum(importances)
        
        self.feature_importances_ = importances
    
    def _traverse_for_importance(self, node, importances):
        """Recursively traverse tree to calculate feature importance."""
        if node is None or node.value is not None:
            return
        
        importances[node.feature] += 1
        self._traverse_for_importance(node.left, importances)
        self._traverse_for_importance(node.right, importances)
    
    def predict(self, X):
        """Predict class labels using majority voting."""
        X = np.array(X)
        
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        
        predictions = []
        for i in range(X.shape[0]):
            votes = tree_predictions[:, i]
            most_common = Counter(votes).most_common(1)[0][0]
            predictions.append(most_common)
        
        return np.array(predictions)
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        X = np.array(X)
        
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        
        n_samples = X.shape[0]
        probabilities = np.zeros((n_samples, self.n_classes_))
        
        for i in range(n_samples):
            votes = tree_predictions[:, i]
            for class_label in range(self.n_classes_):
                probabilities[i, class_label] = np.sum(votes == class_label) / self.n_estimators
        
        return probabilities
    
    def score(self, X, y):
        """Calculate accuracy score."""
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)
    
    def get_params(self):
        """Get model parameters."""
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'max_features': self.max_features,
            'criterion': self.criterion,
            'bootstrap': self.bootstrap
        }
    
    def get_tree_stats(self):
        """Get statistics about trees in the forest."""
        depths = [tree.get_depth() for tree in self.trees]
        n_leaves = [tree.get_n_leaves() for tree in self.trees]
        
        return {
            'avg_depth': np.mean(depths),
            'max_depth': np.max(depths),
            'min_depth': np.min(depths),
            'avg_leaves': np.mean(n_leaves),
            'max_leaves': np.max(n_leaves),
            'min_leaves': np.min(n_leaves)
        }

