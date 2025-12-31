# loan_predictor.py
# Build Logistic Regression & Random Forest models

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("loan_data.csv")
X = df.drop("loan_status",axis=1)
y = df["loan_status"]

cat = ["education"]
pre = ColumnTransformer([("cat",OneHotEncoder(),cat)], remainder="passthrough")

log_reg = Pipeline([("prep",pre),("clf",LogisticRegression())])
rf = Pipeline([("prep",pre),("clf",RandomForestClassifier(n_estimators=50,random_state=42))])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

log_reg.fit(X_train,y_train)
rf.fit(X_train,y_train)

y_prob_lr = log_reg.predict_proba(X_test)[:,1]
y_prob_rf = rf.predict_proba(X_test)[:,1]

print("Logistic Regression AUC:", roc_auc_score(y_test,y_prob_lr))
print("Random Forest AUC:", roc_auc_score(y_test,y_prob_rf))
