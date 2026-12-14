# =============================================================================
# classifier.py - My first machine learning model: classifying breast tumours
# =============================================================================
# Run with:  python classifier.py

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

here = Path(__file__).parent
output = here / "output"
output.mkdir(exist_ok=True)


# =============================================================================
# STEP 1 - Load the data
# =============================================================================
# What I did: Loaded the Wisconsin breast cancer data, which comes with
#   scikit-learn: 569 tumour samples, each described by 30 measurements of the
#   cell nuclei seen under a microscope.
# Why: It is clean and well documented, so I can focus on learning how to
#   train and test a model.

data = load_breast_cancer(as_frame=True)
X = data.data
# scikit-learn codes 0 = malignant, 1 = benign; I flipped it so 1 = malignant,
# because the thing we most want to find is cancer.
y = 1 - data.target
print(X.shape)
print(y.value_counts().rename({1: "malignant", 0: "benign"}))

# How I checked the results: 212 malignant and 357 benign, matching the
#   documentation.


# =============================================================================
# STEP 2 - Split into training and test sets
# =============================================================================
# What I did: Kept 25% of the samples aside as a test set, with the same mix of
#   malignant and benign in each part (stratify).
# Why: A model must be judged on data it has not seen, otherwise it can look
#   good just by memorising the training data.

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"Training: {len(X_train)}, test: {len(X_test)}")


# =============================================================================
# STEP 3 - Train a logistic regression model
# =============================================================================
# What I did: Scaled every measurement to a similar range, then fitted a
#   logistic regression, all inside one pipeline.
# Why: Logistic regression is simple and easy to explain. Scaling stops large
#   measurements (like area) from dominating small ones (like smoothness).
#   Putting the scaler in a pipeline means it learns only from the training
#   data, so no information leaks from the test set.

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)


# =============================================================================
# STEP 4 - Test the model
# =============================================================================
# What I did: Predicted the test samples and compared them with the truth.
# Why: Accuracy on its own can hide the most important mistakes, so I also
#   worked out sensitivity (cancers found) and specificity (benign tumours
#   correctly cleared).

predictions = model.predict(X_test)
matrix = confusion_matrix(y_test, predictions, labels=[1, 0])
true_positive, false_negative = matrix[0]
false_positive, true_negative = matrix[1]

results = pd.DataFrame({
    "measure": ["Accuracy", "Sensitivity (cancers found)", "Specificity (benign correctly cleared)",
                "Missed cancers (false negatives)", "False alarms (false positives)"],
    "value": [f"{accuracy_score(y_test, predictions):.3f}",
              f"{true_positive / (true_positive + false_negative):.3f}",
              f"{true_negative / (true_negative + false_positive):.3f}",
              str(false_negative), str(false_positive)],
})
print(results.to_string(index=False))
results.to_csv(output / "test_results.csv", index=False)

# Issues I came across: confusion_matrix puts the classes in sorted order by
#   default (0 then 1), so I passed labels=[1, 0] to put malignant first and
#   avoid mixing up the false positives and false negatives.

display = ConfusionMatrixDisplay(matrix, display_labels=["Malignant", "Benign"])
fig, ax = plt.subplots(figsize=(4.8, 4.2))
display.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Test set (143 samples)", loc="left")
fig.tight_layout()
fig.savefig(output / "confusion_matrix.png", dpi=200)
plt.close(fig)


# =============================================================================
# STEP 5 - Which measurements matter most?
# =============================================================================
# What I did: Listed the five largest coefficients from the scaled model.
# Why: Because the inputs are scaled, larger coefficients mean a measurement
#   has more influence on the prediction.

coefficients = pd.Series(model[-1].coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print(coefficients.head(5).round(2))
coefficients.round(3).to_csv(output / "coefficients.csv", header=["coefficient"])

# How I checked the results: the test-set numbers add up to 143, and the top
#   measurements (texture, symmetry and concave points, which describe how
#   irregular the nuclei look) make clinical sense, because cancer cells tend
#   to have irregular nuclei.
