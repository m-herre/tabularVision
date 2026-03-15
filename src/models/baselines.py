import numpy as np
import torch.nn as nn
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import rtdl_revisiting_models as rtdl


class CatBoostBaseline:
    """Wrapper around CatBoost with a consistent interface."""

    def __init__(
        self,
        task_type: str = "classification",
        seed: int = 42,
        iterations: int = 1000,
        learning_rate: float = 0.1,
        depth: int = 6,
        verbose: int = 0,
    ):
        self.task_type = task_type
        cls = CatBoostClassifier if task_type == "classification" else CatBoostRegressor
        self.model = cls(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            random_seed=seed,
            verbose=verbose,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None):
        eval_set = (X_val, y_val) if X_val is not None else None
        self.model.fit(X_train, y_train, eval_set=eval_set)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class RandomForestBaseline:
    """Wrapper around sklearn RandomForest."""

    def __init__(
        self,
        task_type: str = "classification",
        seed: int = 42,
        n_estimators: int = 500,
    ):
        self.task_type = task_type
        cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
        self.model = cls(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class FTTransformerBaseline(nn.Module):
    """Wrapper around rtdl FT-Transformer for use with our Trainer."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        task_type: str = "classification",
        n_blocks: int = 3,
        d_block: int = 192,
        attention_n_heads: int = 8,
        attention_dropout: float = 0.2,
        ffn_d_hidden_multiplier: float = 4 / 3,
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        self.task_type = task_type
        out_dim = n_classes if task_type == "classification" else 1

        self.model = rtdl.FTTransformer(
            n_cont_features=n_features,
            cat_cardinalities=[],
            d_out=out_dim,
            n_blocks=n_blocks,
            d_block=d_block,
            attention_n_heads=attention_n_heads,
            attention_dropout=attention_dropout,
            ffn_d_hidden_multiplier=ffn_d_hidden_multiplier,
            ffn_dropout=ffn_dropout,
            residual_dropout=residual_dropout,
        )

    def forward(self, x):
        """
        Args:
            x: (batch, d) preprocessed tabular features
        Returns:
            (batch, n_classes) or (batch, 1)
        """
        return self.model(x, x_cat=None)
