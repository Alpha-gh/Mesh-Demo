# mesh-demo (synthetic)

**This is a synthetic demo, not research. One number in the paper is deliberately wrong.**

## Run

```
python evaluate.py --model logreg
python evaluate.py --model nb
```

| Model | Reported in the PDF | Measured by the script |
|---|---|---|
| Logistic Regression (`logreg`) | 97.0% | 97.0% |
| Naive Bayes (`nb`) | 89.8% (deliberately 5 points high) | 84.8% |

`requirements.txt` deliberately leaves out `scikit-learn`, to test detection of undeclared dependencies.
