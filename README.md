# Python: my first classifier, for breast tumours

**Learning path: Python 3 of 3** · previous: [charts](https://github.com/CR-coder79/python-charts-health-spending)

My first machine learning model. It uses measurements of cells from breast tumour samples to predict whether a tumour is malignant (cancer) or benign.

## The question

Can a simple model tell malignant from benign tumours, and what kinds of mistakes does it make?

## What I found

Tested on 143 samples the model had never seen:

| Measure | Result |
|---|---|
| Accuracy | 96.5% |
| Sensitivity (cancers found) | 92.5% |
| Specificity (benign tumours correctly cleared) | 98.9% |
| Missed cancers | 4 |
| False alarms | 1 |

![Confusion matrix](output/confusion_matrix.png)

**Accuracy is not the whole story.** The model was right 96.5% of the time, but it missed 4 of 53 cancers. In a real setting a missed cancer is far worse than a false alarm, so a clinician might prefer a model that finds more cancers even if it raises more false alarms. That trade-off is something I want to learn more about.

The measurements that mattered most describe how irregular the cell nuclei look (texture, symmetry and concave points), which makes sense because cancer cells tend to have irregular nuclei.

## What I did

1. Loaded the data (569 samples, 30 measurements each).
2. Kept 25% aside as a test set, with the same mix of malignant and benign in both parts.
3. Scaled the measurements and fitted a logistic regression, inside a pipeline so the test data could not leak into training.
4. Measured accuracy, sensitivity and specificity, and drew a confusion matrix.

## Things I learned

- Always test on data the model has not seen.
- `confusion_matrix` sorts the classes itself; I had to set the order so I didn't mix up false positives and false negatives.
- Scaling matters for logistic regression, and it must be fitted on the training data only.

## Skills practised

`scikit-learn` · `train_test_split` · `Pipeline` · `StandardScaler` · `LogisticRegression` · confusion matrix · sensitivity and specificity

## How to run it

```bash
pip install -r requirements.txt
python classifier.py
```

## Data

Breast Cancer Wisconsin (Diagnostic) data set, included in scikit-learn. Street, W.N., Wolberg, W.H. and Mangasarian, O.L. (1993) 'Nuclear feature extraction for breast tumor diagnosis', *Proceedings of SPIE*, 1905, pp. 861-870.
