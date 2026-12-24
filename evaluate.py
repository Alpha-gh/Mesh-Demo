"""Synthetic demo: evaluate a classifier on scikit-learn's built-in digits data."""

import argparse

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "nb"], required=True)
    args = parser.parse_args()

    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x / 16.0, y, test_size=0.3, random_state=0, stratify=y
    )
    if args.model == "logreg":
        model = LogisticRegression(max_iter=5000)
    else:
        model = GaussianNB()
    model.fit(x_train, y_train)
    print(f"Test Accuracy: {model.score(x_test, y_test):.4f}")


if __name__ == "__main__":
    main()
