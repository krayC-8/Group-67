"""
Shared helpers for the model training pipelines (train_*.py).
Every model uses the same features, the same train/test split and the same evaluation,
so their results can be compared directly.
"""



RANDOM_STATE:int = 67
TEST_SIZE:float = 0.2

