"""Configuration for the synthetic forecasting demonstration."""

from dataclasses import dataclass, field

HORIZON = 28
SEASON = 7
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SERVICE_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9)
ADI_CUT = 1.32
CV2_CUT = 0.49
SB_CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


@dataclass
class LGBMConfig:
    lags: tuple = (28, 35, 42, 49, 56, 63, 364)
    windows: tuple = (7, 28, 56)
    train_days: int = 730
    params: dict = field(
        default_factory=lambda: {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "num_threads": 4,
            "verbose": -1,
            "seed": 42,
        }
    )
    num_boost_round: int = 400

