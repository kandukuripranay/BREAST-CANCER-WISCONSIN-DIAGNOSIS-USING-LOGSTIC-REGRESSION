# BREAST-CANCER-WISCONSIN-DIAGNOSIS-USING-LOGSTIC-REGRESSION
Breast Cancer Diagnosis using Logistic Regression

Classifies breast tumours as malignant or benign. Logistic regression and gradient descent are written from scratch in NumPy; scikit-learn is used for the train/test split.

College project by K. Pranay and K. Srija, Indian Institute of Management and Commerce, Hyderabad.

Dataset

Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 numeric features. data.csv is exported from the copy bundled with scikit-learn. Source: UCI Machine Learning Repository (CC BY 4.0).

Method
Encode diagnosis: malignant = 1, benign = 0
Min-max scale the features
Split 85% training, 15% testing (random_state=42)
Train with gradient descent (learning rate 0.01, 1000 iterations)
Results
Metric	Value
Train accuracy	90.68%
Test accuracy	88.37%
Test precision (malignant)	100% (22/22)
Test recall (malignant)	68.75% (22/32)
Limitations
The model misses 10 of 32 malignant cases in the test set, so it is not suitable for clinical use.
Scaling uses the full dataset before the split, which leaks a little test information.
Possible improvements

More training iterations, a tuned decision threshold, scaling fitted on training data only, and ROC-AUC evaluation.
