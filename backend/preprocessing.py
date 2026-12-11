"""Feature preparation and preprocessing pipeline for the ExtraaLearn lead-conversion model.

Shared by the training notebook and the Flask backend. The serialized model refers to
prepare_features by module path, so keep the module and function names stable.
"""
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Raw input columns the model expects (the lead ID is excluded)
RAW_FEATURES = [
    "age", "current_occupation", "first_interaction", "profile_completed",
    "website_visits", "time_spent_on_website", "page_views_per_visit", "last_activity",
    "print_media_type1", "print_media_type2", "digital_media", "educational_channels", "referral",
]
BINARY_COLS = ["print_media_type1", "print_media_type2", "digital_media", "educational_channels", "referral"]
ORDINAL_MAP = {"Low": 0, "Medium": 1, "High": 2}
NUM_COLS = ["age", "website_visits", "time_spent_on_website", "page_views_per_visit", "profile_completed"]
CAT_COLS = ["current_occupation", "first_interaction", "last_activity"]


def prepare_features(X):
    """Map Yes/No flags to 1/0 and the profile-completion band to an ordinal score."""
    X = X.copy()
    for col in BINARY_COLS:
        X[col] = X[col].map({"Yes": 1, "No": 0})
    X["profile_completed"] = X["profile_completed"].map(ORDINAL_MAP)
    return X


def build_pipeline(estimator):
    """Raw lead features -> feature preparation -> scaling / one-hot encoding -> estimator."""
    preprocessor = make_column_transformer(
        (StandardScaler(), NUM_COLS),
        (OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("passthrough", BINARY_COLS),
    )
    return make_pipeline(FunctionTransformer(prepare_features), preprocessor, estimator)
