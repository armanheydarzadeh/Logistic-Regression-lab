import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  jaccard_score
from sklearn.preprocessing import LabelEncoder , OneHotEncoder
from sklearn.preprocessing import StandardScaler





df = pd.read_csv("Bank Customer Churn Prediction.csv")
X = df[[ 'credit_score', 'gender', 'age', 'tenure',
       'balance', 'products_number' , 'country', 'active_member' , 'credit_card' ,
       'estimated_salary']]
Y =df['churn']
X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.2 , random_state=4 
                                                       , stratify=Y)

encoder = LabelEncoder()
X_train["gender"] = encoder.fit_transform(X_train["gender"])
X_test["gender"] = encoder.transform(X_test["gender"])

encoder2 = OneHotEncoder(
    handle_unknown='ignore',
    sparse_output=False
)

country_train = encoder2.fit_transform(
    X_train[["country"]]
)

country_test = encoder2.transform(
    X_test[["country"]]
)

columns = encoder2.get_feature_names_out(["country"])

country_train = pd.DataFrame(
    country_train,
    columns=columns,
    index=X_train.index
)

country_test = pd.DataFrame(
    country_test,
    columns=columns,
    index=X_test.index
)

X_train = pd.concat(
    [X_train.drop(columns=["country"]), country_train],
    axis=1
)

X_test = pd.concat(
    [X_test.drop(columns=["country"]), country_test],
    axis=1
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

LR = LogisticRegression(alpha = 10, solver='lbfgs' , max_iter=1000).fit(X_train , Y_train)
yhat = LR.predict(X_test)
yhat_prob = LR.predict_proba(X_test)

print(jaccard_score(Y_test , yhat , pos_label=1))







