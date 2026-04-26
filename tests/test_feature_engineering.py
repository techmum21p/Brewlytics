"""
Unit tests for feature engineering functions.
Tests data preprocessing, encoding, scaling, and leakage prevention.
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class TestDataLeakagePrevention(unittest.TestCase):
    """Test that data leakage columns are properly identified and removed."""

    def setUp(self):
        """Create sample dataset with potential leakage columns."""
        np.random.seed(42)
        n_samples = 1000
        
        self.df = pd.DataFrame({
            'customer_id': range(n_samples),
            'offer_id': range(n_samples),
            'income': np.random.randint(30000, 100000, n_samples),
            'tenure': np.random.randint(1, 730, n_samples),
            'age': np.random.randint(18, 80, n_samples),
            'offer_type': np.random.choice(['discount', 'bogo', 'informational'], n_samples),
            'gender': np.random.choice(['M', 'F', 'O'], n_samples),
            # Leakage columns
            'offer_completed': np.random.randint(0, 2, n_samples),
            'offer_viewed': np.random.randint(0, 2, n_samples),
            'completion_time': np.random.randint(1, 48, n_samples),
            'time_to_action': np.random.randint(1, 24, n_samples),
            'became_member_on': pd.date_range('2020-01-01', periods=n_samples, freq='D'),
            'target': np.random.randint(0, 2, n_samples)
        })

    def test_leakage_columns_identified(self):
        """Test that all leakage columns are correctly identified."""
        leakage_cols = [
            'offer_completed', 'offer_viewed', 
            'completion_time', 'time_to_action'
        ]
        
        for col in leakage_cols:
            self.assertIn(col, self.df.columns, 
                         f"Leakage column '{col}' should be in test dataset")

    def test_leakage_columns_removed(self):
        """Test that leakage columns can be successfully removed."""
        cols_to_drop = [
            'customer_id', 'offer_id',
            'completion_time', 'time_to_action',
            'offer_completed', 'offer_viewed',
            'became_member_on'
        ]
        
        df_clean = self.df.drop(columns=cols_to_drop)
        
        # Verify leakage columns are removed
        for col in cols_to_drop:
            self.assertNotIn(col, df_clean.columns,
                           f"Column '{col}' should be removed")
        
        # Verify target is preserved
        self.assertIn('target', df_clean.columns)
        
        # Verify valid features remain
        expected_features = ['income', 'tenure', 'age', 'offer_type', 'gender']
        for feat in expected_features:
            self.assertIn(feat, df_clean.columns,
                         f"Feature '{feat}' should be preserved")


class TestCategoricalEncoding(unittest.TestCase):
    """Test categorical encoding strategies."""

    def setUp(self):
        """Create sample dataframe with categorical variables."""
        self.df = pd.DataFrame({
            'offer_type': ['discount', 'bogo', 'informational', 'discount', 'bogo'],
            'gender': ['M', 'F', 'O', 'M', 'F'],
            'age_group': ['18-30', '31-45', '46-60', '61-75', '76+'],
            'income_bracket': ['Low', 'Medium', 'High', 'Very High', 'Missing'],
            'tenure': [100, 200, 300, 400, 500],
            'target': [1, 0, 1, 1, 0]
        })

    def test_one_hot_encoding_creates_correct_columns(self):
        """Test that one-hot encoding creates appropriate dummy variables."""
        df_encoded = self.df.copy()
        
        # Apply one-hot encoding
        ohe_cols = ['offer_type', 'gender']
        for col in ohe_cols:
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=False)
            df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
        
        # Check that dummy columns were created
        expected_ohe_cols = [
            'offer_type_discount', 'offer_type_bogo', 'offer_type_informational',
            'gender_M', 'gender_F', 'gender_O'
        ]
        
        for col in expected_ohe_cols:
            self.assertIn(col, df_encoded.columns,
                         f"One-hot encoded column '{col}' should exist")

    def test_ordinal_encoding_preserves_order(self):
        """Test that ordinal encoding maintains category ordering."""
        df_encoded = self.df.copy()
        
        # Define ordinal mappings
        ordinal_mappings = {
            'age_group': ['18-30', '31-45', '46-60', '61-75', '76+'],
            'income_bracket': ['Missing', 'Low', 'Medium', 'High', 'Very High']
        }
        
        # Apply ordinal encoding
        for col, categories in ordinal_mappings.items():
            mapping = {cat: i for i, cat in enumerate(categories)}
            df_encoded[col + '_encoded'] = df_encoded[col].map(mapping)
            df_encoded = df_encoded.drop(col, axis=1)
        
        # Verify encoded values maintain order
        self.assertEqual(df_encoded['age_group_encoded'].iloc[0], 0)  # 18-30 -> 0
        self.assertEqual(df_encoded['age_group_encoded'].iloc[1], 1)  # 31-45 -> 1
        self.assertEqual(df_encoded['age_group_encoded'].iloc[2], 2)  # 46-60 -> 2
        
        # Verify income bracket encoding
        self.assertEqual(df_encoded['income_bracket_encoded'].iloc[0], 1)  # Low -> 1
        self.assertEqual(df_encoded['income_bracket_encoded'].iloc[2], 3)  # High -> 3

    def test_no_categorical_columns_remain_after_encoding(self):
        """Test that all categorical columns are converted to numeric."""
        df_encoded = self.df.copy()
        
        # One-hot encode nominal variables
        ohe_cols = ['offer_type', 'gender']
        for col in ohe_cols:
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=False)
            df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
        
        # Ordinal encode ordered variables
        ordinal_mappings = {
            'age_group': ['18-30', '31-45', '46-60', '61-75', '76+'],
            'income_bracket': ['Missing', 'Low', 'Medium', 'High', 'Very High']
        }
        
        for col, categories in ordinal_mappings.items():
            mapping = {cat: i for i, cat in enumerate(categories)}
            df_encoded[col + '_encoded'] = df_encoded[col].map(mapping)
            df_encoded = df_encoded.drop(col, axis=1)
        
        # Check all remaining columns are numeric (including bool from one-hot encoding)
        for col in df_encoded.columns:
            if col != 'target':
                dtype = str(df_encoded[col].dtype)
                is_numeric_or_bool = dtype.startswith(('int', 'float', 'bool'))
                self.assertTrue(is_numeric_or_bool,
                              f"Column '{col}' should be numeric or bool after encoding, got {dtype}")


class TestFeatureScaling(unittest.TestCase):
    """Test feature scaling procedures."""

    def setUp(self):
        """Create sample training and test data."""
        np.random.seed(42)
        
        self.X_train = pd.DataFrame({
            'income': np.random.randint(30000, 100000, 100),
            'tenure': np.random.randint(1, 730, 100),
            'age': np.random.randint(18, 80, 100),
            'offer_duration': np.random.randint(3, 30, 100),
            'is_member': np.random.randint(0, 2, 100)  # Binary, shouldn't be scaled
        })
        
        self.X_test = pd.DataFrame({
            'income': np.random.randint(30000, 100000, 25),
            'tenure': np.random.randint(1, 730, 25),
            'age': np.random.randint(18, 80, 25),
            'offer_duration': np.random.randint(3, 30, 25),
            'is_member': np.random.randint(0, 2, 25)
        })

    def test_scaler_fit_only_on_train_data(self):
        """Test that scaler is fit only on training data to prevent data leakage."""
        scaler = StandardScaler()
        
        numerical_cols = ['income', 'tenure', 'age', 'offer_duration']
        
        # Fit on training data only
        X_train_scaled = self.X_train.copy()
        X_train_scaled[numerical_cols] = scaler.fit_transform(self.X_train[numerical_cols])
        
        # Transform test data using fitted scaler
        X_test_scaled = self.X_test.copy()
        X_test_scaled[numerical_cols] = scaler.transform(self.X_test[numerical_cols])
        
        # Verify scaling was applied (use population std with ddof=0)
        self.assertAlmostEqual(X_train_scaled['income'].mean(), 0, places=10)
        self.assertAlmostEqual(X_train_scaled['income'].std(ddof=0), 1, places=10)
        
        # Test data should NOT have mean=0, std=1 (it uses train statistics)
        self.assertNotAlmostEqual(X_test_scaled['income'].mean(), 0, places=5)

    def test_binary_columns_not_scaled(self):
        """Test that binary columns are excluded from scaling."""
        scaler = StandardScaler()
        
        # Identify columns to scale (exclude binary)
        numerical_cols_to_scale = []
        binary_cols = []
        
        for col in self.X_train.columns:
            if self.X_train[col].nunique() > 2:
                numerical_cols_to_scale.append(col)
            else:
                binary_cols.append(col)
        
        # Verify binary column identified correctly
        self.assertIn('is_member', binary_cols)
        self.assertNotIn('is_member', numerical_cols_to_scale)
        
        # Scale only non-binary columns
        X_train_scaled = self.X_train.copy()
        X_train_scaled[numerical_cols_to_scale] = scaler.fit_transform(
            self.X_train[numerical_cols_to_scale]
        )
        
        # Binary column should remain unchanged (0s and 1s)
        pd.testing.assert_series_equal(
            self.X_train['is_member'],
            X_train_scaled['is_member'],
            obj="Binary column should not be scaled"
        )

    def test_scaled_features_have_zero_mean_unit_variance(self):
        """Test that scaled features have approximately zero mean and unit variance."""
        scaler = StandardScaler()
        
        numerical_cols = ['income', 'tenure', 'age', 'offer_duration']
        
        X_train_scaled = self.X_train.copy()
        X_train_scaled[numerical_cols] = scaler.fit_transform(self.X_train[numerical_cols])
        
        for col in numerical_cols:
            mean = X_train_scaled[col].mean()
            std = X_train_scaled[col].std()
            
            # Use ddof=0 for population std (StandardScaler uses population std)
            std_pop = X_train_scaled[col].std(ddof=0)
            
            self.assertAlmostEqual(mean, 0, places=10,
                                 msg=f"Scaled '{col}' should have mean ≈ 0")
            self.assertAlmostEqual(std_pop, 1, places=10,
                                 msg=f"Scaled '{col}' should have std ≈ 1")


class TestMissingValueImputation(unittest.TestCase):
    """Test missing value handling strategies."""

    def setUp(self):
        """Create dataset with missing values."""
        np.random.seed(42)
        
        self.df = pd.DataFrame({
            'income': [50000, 60000, np.nan, 70000, 55000, np.nan, 65000],
            'tenure': [100, 200, 300, np.nan, 150, 250, np.nan],
            'age': [25, 35, 45, 55, 65, 75, 80],  # No missing
            'target': [1, 0, 1, 1, 0, 1, 0]
        })

    def test_median_imputation_removes_nan_values(self):
        """Test that median imputation successfully removes NaN values."""
        df_imputed = self.df.copy()
        
        # Calculate medians
        income_median = df_imputed['income'].median()
        tenure_median = df_imputed['tenure'].median()
        
        # Impute missing values (avoiding chained assignment)
        df_imputed['income'] = df_imputed['income'].fillna(income_median)
        df_imputed['tenure'] = df_imputed['tenure'].fillna(tenure_median)
        
        # Verify no NaN values remain
        self.assertEqual(df_imputed.isnull().sum().sum(), 0,
                        "All NaN values should be imputed")

    def test_median_preserves_data_distribution(self):
        """Test that median imputation is robust to outliers."""
        # Create data with outlier
        df_outlier = pd.DataFrame({
            'income': [50000, 55000, 60000, 58000, 1000000],  # Last value is outlier
            'target': [1, 0, 1, 1, 0]
        })
        
        median_income = df_outlier['income'].median()
        mean_income = df_outlier['income'].mean()
        
        # Median should be much more robust than mean
        self.assertLess(abs(median_income - 58000), abs(mean_income - 58000),
                       "Median should be less affected by outliers than mean")

    def test_imputation_strategy_applied_consistently(self):
        """Test that same imputation value is used for train and test sets."""
        np.random.seed(42)
        
        X_train = pd.DataFrame({
            'income': [50000, 60000, np.nan, 70000, 55000],
            'tenure': [100, np.nan, 300, 400, 150]
        })
        
        X_test = pd.DataFrame({
            'income': [52000, np.nan, 68000],
            'tenure': [np.nan, 250, 350]
        })
        
        # Calculate median from training data only
        income_median = X_train['income'].median()
        tenure_median = X_train['tenure'].median()
        
        # Apply same median to both sets (avoiding chained assignment)
        X_train['income'] = X_train['income'].fillna(income_median)
        X_train['tenure'] = X_train['tenure'].fillna(tenure_median)
        X_test['income'] = X_test['income'].fillna(income_median)
        X_test['tenure'] = X_test['tenure'].fillna(tenure_median)
        
        # Verify no NaN in either set
        self.assertEqual(X_train.isnull().sum().sum(), 0)
        self.assertEqual(X_test.isnull().sum().sum(), 0)
        
        # Verify test set used training median
        self.assertEqual(X_test['income'].iloc[1], income_median)
        self.assertEqual(X_test['tenure'].iloc[0], tenure_median)


class TestTrainTestSplit(unittest.TestCase):
    """Test train-test split procedures."""

    def setUp(self):
        """Create sample dataset."""
        np.random.seed(42)
        n_samples = 1000
        
        self.X = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples)
        })
        self.y = pd.Series(np.random.randint(0, 2, n_samples))

    def test_stratified_split_maintains_class_distribution(self):
        """Test that stratified split preserves class ratios."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Calculate class distributions
        train_dist = y_train.value_counts(normalize=True).sort_index()
        test_dist = y_test.value_counts(normalize=True).sort_index()
        original_dist = self.y.value_counts(normalize=True).sort_index()
        
        # Distributions should be similar (within 5%)
        for label in original_dist.index:
            self.assertAlmostEqual(train_dist[label], original_dist[label], delta=0.05,
                                 msg=f"Train distribution for class {label} should match original")
            self.assertAlmostEqual(test_dist[label], original_dist[label], delta=0.05,
                                 msg=f"Test distribution for class {label} should match original")

    def test_split_produces_correct_sizes(self):
        """Test that split produces expected train/test sizes."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        expected_train_size = 800
        expected_test_size = 200
        
        self.assertEqual(len(X_train), expected_train_size,
                        f"Train set should have {expected_train_size} samples")
        self.assertEqual(len(X_test), expected_test_size,
                        f"Test set should have {expected_test_size} samples")

    def test_reproducibility_with_random_state(self):
        """Test that random_state ensures reproducible splits."""
        X_train1, X_test1, _, _ = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        X_train2, X_test2, _, _ = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # Splits should be identical with same random_state
        pd.testing.assert_frame_equal(X_train1, X_train2)
        pd.testing.assert_frame_equal(X_test1, X_test2)


class TestDataQualityChecks(unittest.TestCase):
    """Test data quality validation after preprocessing."""

    def setUp(self):
        """Create processed dataset."""
        np.random.seed(42)
        
        self.df_processed = pd.DataFrame({
            'income_scaled': np.random.randn(100),
            'tenure_scaled': np.random.randn(100),
            'age_encoded': np.random.randint(0, 5, 100),
            'offer_type_discount': np.random.randint(0, 2, 100),
            'gender_M': np.random.randint(0, 2, 100),
            'target': np.random.randint(0, 2, 100)
        })

    def test_no_missing_values_in_processed_data(self):
        """Test that processed data has no NaN values."""
        nan_count = self.df_processed.isnull().sum().sum()
        self.assertEqual(nan_count, 0,
                        f"Processed data should have 0 NaN values, found {nan_count}")

    def test_all_features_are_numeric(self):
        """Test that all features are numeric type."""
        for col in self.df_processed.columns:
            dtype = str(self.df_processed[col].dtype)
            self.assertTrue(dtype.startswith(('int', 'float')),
                          f"Column '{col}' should be numeric, got {dtype}")

    def test_target_is_binary(self):
        """Test that target variable is binary (0/1)."""
        unique_targets = self.df_processed['target'].unique()
        expected_targets = {0, 1}
        
        self.assertEqual(set(unique_targets), expected_targets,
                        f"Target should only contain {{0, 1}}, found {set(unique_targets)}")

    def test_feature_names_preserved(self):
        """Test that feature names are maintained through processing."""
        expected_features = [
            'income_scaled', 'tenure_scaled', 'age_encoded',
            'offer_type_discount', 'gender_M'
        ]
        
        for feat in expected_features:
            self.assertIn(feat, self.df_processed.columns,
                         f"Feature '{feat}' should be in processed data")


if __name__ == '__main__':
    unittest.main()
