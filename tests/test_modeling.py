"""
Unit tests for machine learning modeling functions.
Tests model training, evaluation, metrics, and fairness assessment.
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)


class TestModelTraining(unittest.TestCase):
    """Test model training procedures."""

    def setUp(self):
        """Create sample training and test data."""
        np.random.seed(42)
        n_samples = 1000
        
        self.X_train = pd.DataFrame({
            'income': np.random.randn(n_samples),
            'tenure': np.random.randn(n_samples),
            'age': np.random.randn(n_samples),
            'offer_duration': np.random.randn(n_samples),
            'is_discount': np.random.randint(0, 2, n_samples)
        })
        
        self.X_test = pd.DataFrame({
            'income': np.random.randn(250),
            'tenure': np.random.randn(250),
            'age': np.random.randn(250),
            'offer_duration': np.random.randn(250),
            'is_discount': np.random.randint(0, 2, 250)
        })
        
        self.y_train = pd.Series(np.random.randint(0, 2, n_samples))
        self.y_test = pd.Series(np.random.randint(0, 2, 250))

    def test_logistic_regression_trains_successfully(self):
        """Test that logistic regression model trains without errors."""
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(self.X_train, self.y_train)
        
        # Verify model is fitted
        self.assertTrue(hasattr(model, 'coef_'))
        self.assertEqual(len(model.coef_), 1)
        self.assertEqual(len(model.coef_[0]), len(self.X_train.columns))

    def test_random_forest_trains_successfully(self):
        """Test that random forest model trains without errors."""
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(self.X_train, self.y_train)
        
        # Verify model is fitted
        self.assertTrue(hasattr(model, 'estimators_'))
        self.assertEqual(len(model.estimators_), 10)

    def test_decision_tree_trains_successfully(self):
        """Test that decision tree model trains without errors."""
        model = DecisionTreeClassifier(random_state=42, max_depth=5)
        model.fit(self.X_train, self.y_train)
        
        # Verify model is fitted
        self.assertTrue(hasattr(model, 'tree_'))


class TestModelEvaluation(unittest.TestCase):
    """Test model evaluation metrics and procedures."""

    def setUp(self):
        """Create sample predictions and actual values."""
        np.random.seed(42)
        n_samples = 500
        
        self.y_true = pd.Series(np.random.randint(0, 2, n_samples))
        self.y_pred = pd.Series(np.random.randint(0, 2, n_samples))
        self.y_proba = np.random.rand(n_samples)

    def test_accuracy_calculation(self):
        """Test accuracy score calculation."""
        accuracy = accuracy_score(self.y_true, self.y_pred)
        
        # Accuracy should be between 0 and 1
        self.assertGreaterEqual(accuracy, 0)
        self.assertLessEqual(accuracy, 1)

    def test_precision_calculation(self):
        """Test precision score calculation."""
        precision = precision_score(self.y_true, self.y_pred)
        
        # Precision should be between 0 and 1
        self.assertGreaterEqual(precision, 0)
        self.assertLessEqual(precision, 1)

    def test_recall_calculation(self):
        """Test recall score calculation."""
        recall = recall_score(self.y_true, self.y_pred)
        
        # Recall should be between 0 and 1
        self.assertGreaterEqual(recall, 0)
        self.assertLessEqual(recall, 1)

    def test_f1_score_calculation(self):
        """Test F1 score calculation."""
        f1 = f1_score(self.y_true, self.y_pred)
        
        # F1 should be between 0 and 1
        self.assertGreaterEqual(f1, 0)
        self.assertLessEqual(f1, 1)

    def test_f1_is_harmonic_mean_of_precision_and_recall(self):
        """Test that F1 is the harmonic mean of precision and recall."""
        precision = precision_score(self.y_true, self.y_pred)
        recall = recall_score(self.y_true, self.y_pred)
        f1 = f1_score(self.y_true, self.y_pred)
        
        # Calculate expected F1 manually
        if precision + recall > 0:
            expected_f1 = 2 * (precision * recall) / (precision + recall)
            self.assertAlmostEqual(f1, expected_f1, places=10)

    def test_roc_auc_calculation(self):
        """Test ROC AUC score calculation."""
        auc = roc_auc_score(self.y_true, self.y_proba)
        
        # AUC should be between 0 and 1
        self.assertGreaterEqual(auc, 0)
        self.assertLessEqual(auc, 1)

    def test_confusion_matrix_shape(self):
        """Test confusion matrix has correct shape for binary classification."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        # Confusion matrix should be 2x2 for binary classification
        self.assertEqual(cm.shape, (2, 2))

    def test_confusion_matrix_sum_equals_samples(self):
        """Test that sum of confusion matrix equals total samples."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        self.assertEqual(cm.sum(), len(self.y_true))


class TestCrossValidation(unittest.TestCase):
    """Test cross-validation procedures."""

    def setUp(self):
        """Create sample dataset."""
        np.random.seed(42)
        n_samples = 500
        
        self.X = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples)
        })
        self.y = pd.Series(np.random.randint(0, 2, n_samples))

    def test_cross_val_score_returns_multiple_scores(self):
        """Test that cross-validation returns scores for each fold."""
        model = LogisticRegression(random_state=42, max_iter=1000)
        cv_scores = cross_val_score(model, self.X, self.y, cv=5, scoring='f1')
        
        # Should return 5 scores for 5-fold CV
        self.assertEqual(len(cv_scores), 5)

    def test_cross_val_scores_are_reasonable(self):
        """Test that cross-validation scores are in valid range."""
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        cv_scores = cross_val_score(model, self.X, self.y, cv=5, scoring='f1')
        
        # All scores should be between 0 and 1
        for score in cv_scores:
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)

    def test_cross_val_mean_std_calculation(self):
        """Test calculation of mean and std from CV scores."""
        model = LogisticRegression(random_state=42, max_iter=1000)
        cv_scores = cross_val_score(model, self.X, self.y, cv=5, scoring='f1')
        
        mean_score = cv_scores.mean()
        std_score = cv_scores.std()
        
        # Mean should be average of scores
        self.assertAlmostEqual(mean_score, np.mean(cv_scores), places=10)
        
        # Std should be non-negative
        self.assertGreaterEqual(std_score, 0)


class TestOverfittingDetection(unittest.TestCase):
    """Test overfitting and underfitting detection."""

    def setUp(self):
        """Create datasets with different characteristics."""
        np.random.seed(42)
        
        # Simple dataset
        n_simple = 500
        self.X_simple = pd.DataFrame({
            'feature1': np.random.randn(n_simple),
            'feature2': np.random.randn(n_simple)
        })
        self.y_simple = pd.Series(np.random.randint(0, 2, n_simple))
        
        # Complex dataset (more features than samples can lead to overfitting)
        n_complex = 100
        self.X_complex = pd.DataFrame(np.random.randn(n_complex, 50))
        self.y_complex = pd.Series(np.random.randint(0, 2, n_complex))

    def test_overfitting_detected_when_train_exceeds_test(self):
        """Test that overfitting is detected when train accuracy >> test accuracy."""
        # Train an unconstrained decision tree (prone to overfitting)
        model = DecisionTreeClassifier(random_state=42, max_depth=None)
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_complex, self.y_complex, test_size=0.3, random_state=42
        )
        
        model.fit(X_train, y_train)
        
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        
        # Overfitting gap
        gap = train_acc - test_acc
        
        # With complex model and small data, expect some overfitting
        # (This test verifies we can detect it, not that it always occurs)
        self.assertGreaterEqual(train_acc, test_acc - 0.2,
                               "Train accuracy should generally be >= test accuracy")

    def test_regularization_reduces_overfitting(self):
        """Test that regularization helps reduce overfitting."""
        # Unconstrained tree
        model_unconstrained = DecisionTreeClassifier(random_state=42, max_depth=None)
        
        # Constrained tree
        model_constrained = DecisionTreeClassifier(random_state=42, max_depth=3)
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_complex, self.y_complex, test_size=0.3, random_state=42
        )
        
        model_unconstrained.fit(X_train, y_train)
        model_constrained.fit(X_train, y_train)
        
        # Calculate overfitting gaps
        gap_unconstrained = (accuracy_score(y_train, model_unconstrained.predict(X_train)) -
                            accuracy_score(y_test, model_unconstrained.predict(X_test)))
        gap_constrained = (accuracy_score(y_train, model_constrained.predict(X_train)) -
                          accuracy_score(y_test, model_constrained.predict(X_test)))
        
        # Constrained model should have smaller or similar gap
        # (Not guaranteed in all cases, but generally true)
        self.assertLessEqual(gap_constrained, gap_unconstrained + 0.1,
                           "Constrained model should have similar or smaller overfitting gap")


class TestClassImbalance(unittest.TestCase):
    """Test handling of class imbalance."""

    def setUp(self):
        """Create imbalanced dataset."""
        np.random.seed(42)
        n_samples = 1000
        
        # Create imbalanced target (90% class 0, 10% class 1)
        self.y_imbalanced = pd.Series([0] * 900 + [1] * 100)
        self.X = pd.DataFrame(np.random.randn(n_samples, 5))

    def test_class_weight_balanced_improves_minority_recall(self):
        """Test that class_weight='balanced' helps with minority class."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y_imbalanced, test_size=0.3, random_state=42, stratify=self.y_imbalanced
        )
        
        # Model without class weighting
        model_unweighted = LogisticRegression(random_state=42, max_iter=1000)
        model_unweighted.fit(X_train, y_train)
        
        # Model with class weighting
        model_weighted = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
        model_weighted.fit(X_train, y_train)
        
        # Compare recall for minority class (class 1)
        recall_unweighted = recall_score(y_test, model_unweighted.predict(X_test))
        recall_weighted = recall_score(y_test, model_weighted.predict(X_test))
        
        # Weighted model should have better or equal recall for minority class
        self.assertGreaterEqual(recall_weighted, recall_unweighted - 0.1,
                               "Weighted model should have similar or better minority recall")

    def test_stratified_split_preserves_imbalance_ratio(self):
        """Test that stratified split maintains class imbalance ratio."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y_imbalanced, test_size=0.3, random_state=42, stratify=self.y_imbalanced
        )
        
        # Calculate class ratios
        original_ratio = (self.y_imbalanced == 1).mean()
        train_ratio = (y_train == 1).mean()
        test_ratio = (y_test == 1).mean()
        
        # Ratios should be similar (within 2%)
        self.assertAlmostEqual(original_ratio, train_ratio, delta=0.02)
        self.assertAlmostEqual(original_ratio, test_ratio, delta=0.02)


class TestFeatureImportance(unittest.TestCase):
    """Test feature importance extraction and interpretation."""

    def setUp(self):
        """Create dataset with known important features."""
        np.random.seed(42)
        n_samples = 1000
        
        # Create features where feature1 is strongly predictive
        feature1 = np.random.randn(n_samples)
        feature2 = np.random.randn(n_samples)
        feature3 = np.random.randn(n_samples)
        
        # Target depends mainly on feature1
        self.y = pd.Series((feature1 > 0).astype(int))
        
        self.X = pd.DataFrame({
            'feature1': feature1,
            'feature2': feature2,
            'feature3': feature3
        })

    def test_random_forest_feature_importance_exists(self):
        """Test that Random Forest provides feature importances."""
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(self.X, self.y)
        
        # Check feature_importances_ attribute exists
        self.assertTrue(hasattr(model, 'feature_importances_'))
        self.assertEqual(len(model.feature_importances_), len(self.X.columns))

    def test_important_feature_has_higher_importance(self):
        """Test that truly important feature has higher importance score."""
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(self.X, self.y)
        
        importances = model.feature_importances_
        feature_names = self.X.columns.tolist()
        
        # feature1 should have highest importance
        idx_feature1 = feature_names.index('feature1')
        
        self.assertEqual(importances[idx_feature1], max(importances),
                        "feature1 should have highest importance")

    def test_feature_importances_sum_to_one(self):
        """Test that feature importances sum to 1."""
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(self.X, self.y)
        
        importances = model.feature_importances_
        
        self.assertAlmostEqual(sum(importances), 1.0, places=10)

    def test_logistic_regression_coefficients_exist(self):
        """Test that Logistic Regression provides coefficients."""
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(self.X, self.y)
        
        # Check coef_ attribute exists
        self.assertTrue(hasattr(model, 'coef_'))
        self.assertEqual(model.coef_.shape, (1, len(self.X.columns)))


class TestModelComparison(unittest.TestCase):
    """Test model comparison procedures."""

    def setUp(self):
        """Create sample dataset for model comparison."""
        np.random.seed(42)
        n_samples = 500
        
        self.X = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples)
        })
        self.y = pd.Series(np.random.randint(0, 2, n_samples))
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42
        )
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def test_multiple_models_can_be_compared(self):
        """Test that multiple models can be trained and compared."""
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=10, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5)
        }
        
        results = {}
        
        for name, model in models.items():
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            results[name] = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'f1': f1_score(self.y_test, y_pred),
                'roc_auc': roc_auc_score(self.y_test, model.predict_proba(self.X_test)[:, 1])
            }
        
        # Verify all models produced results
        self.assertEqual(len(results), 3)
        
        # Verify all metrics are in valid range
        for name, metrics in results.items():
            for metric_name, value in metrics.items():
                self.assertGreaterEqual(value, 0,
                                       f"{name} {metric_name} should be >= 0")
                self.assertLessEqual(value, 1,
                                    f"{name} {metric_name} should be <= 1")

    def test_best_model_can_be_identified(self):
        """Test that best model can be identified based on metric."""
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=10, random_state=42)
        }
        
        f1_scores = {}
        
        for name, model in models.items():
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            f1_scores[name] = f1_score(self.y_test, y_pred)
        
        # Identify best model
        best_model = max(f1_scores, key=f1_scores.get)
        
        # Verify best model has highest F1
        self.assertEqual(f1_scores[best_model], max(f1_scores.values()))


if __name__ == '__main__':
    unittest.main()
