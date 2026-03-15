import numpy as np
import pytest

from src.data.datasets import DATASET_REGISTRY, load_dataset
from src.data.synthetic import generate_synthetic_interaction_data


@pytest.fixture(scope="module")
def credit_g_data():
    """Load credit-g once for all tests in this module."""
    return load_dataset("credit-g", seed=42)


class TestLoadDataset:
    def test_credit_g_shape(self, credit_g_data):
        data = credit_g_data
        assert data["X_train"].shape[1] == 20
        assert data["task_type"] == "classification"
        assert data["n_classes"] == 2

    def test_credit_g_total_samples(self, credit_g_data):
        data = credit_g_data
        n = data["X_train"].shape[0] + data["X_val"].shape[0] + data["X_test"].shape[0]
        assert n == 1000

    def test_preprocessing_applied(self, credit_g_data):
        data = credit_g_data
        # Train set should be approximately standardized
        means = np.abs(data["X_train"].mean(axis=0))
        assert means.max() < 0.2  # roughly zero-mean after standardization

    def test_dtypes(self, credit_g_data):
        data = credit_g_data
        assert data["X_train"].dtype == np.float32
        assert data["y_train"].dtype == np.int64

    def test_reproducibility(self):
        data1 = load_dataset("credit-g", seed=42)
        data2 = load_dataset("credit-g", seed=42)
        np.testing.assert_array_equal(data1["X_train"], data2["X_train"])
        np.testing.assert_array_equal(data1["y_train"], data2["y_train"])

    def test_different_seeds_differ(self):
        data1 = load_dataset("credit-g", seed=42)
        data2 = load_dataset("credit-g", seed=123)
        assert not np.array_equal(data1["X_train"], data2["X_train"])

    def test_registry_has_expected_datasets(self):
        expected = {"credit-g", "diabetes", "vehicle", "california", "higgs"}
        assert set(DATASET_REGISTRY.keys()) == expected


class TestSyntheticData:
    def test_shapes(self):
        data = generate_synthetic_interaction_data(n=500, d=20, seed=42)
        total = data["X_train"].shape[0] + data["X_val"].shape[0] + data["X_test"].shape[0]
        assert total == 500
        assert data["X_train"].shape[1] == 20
        assert data["task_type"] == "classification"
        assert data["n_classes"] == 2

    def test_dtypes(self):
        data = generate_synthetic_interaction_data(n=200, d=10, seed=42)
        assert data["X_train"].dtype == np.float32
        assert data["y_train"].dtype == np.int64

    def test_balanced_classes(self):
        data = generate_synthetic_interaction_data(n=1000, d=10, seed=42)
        y_all = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])
        assert abs(y_all.mean() - 0.5) < 0.05

    def test_interaction_pairs_count(self):
        data = generate_synthetic_interaction_data(n=100, d=30, seed=42)
        assert len(data["interaction_pairs"]) == 15  # d // 2

    def test_reproducibility(self):
        d1 = generate_synthetic_interaction_data(n=200, d=10, seed=42)
        d2 = generate_synthetic_interaction_data(n=200, d=10, seed=42)
        np.testing.assert_array_equal(d1["X_train"], d2["X_train"])
        assert d1["interaction_pairs"] == d2["interaction_pairs"]

    @pytest.mark.parametrize("d", [10, 30, 50])
    def test_various_d(self, d):
        data = generate_synthetic_interaction_data(n=200, d=d, seed=42)
        assert data["X_train"].shape[1] == d
