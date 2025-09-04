# %%
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
from sklearn import tree
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, r2_score
from imblearn.over_sampling import SMOTE

# %%
#pip install scikit-learn pandas numpy imbalanced-learn
#pip install matplotlib

# %%
def preprocess(df):
        df = df.copy()

        # Drop irrelevant columns
        df.drop(columns=["Facet", "Inclination", "Water_Level", "Observation_ID"], errors="ignore", inplace=True)

        # Fix slope
        if "Slope" in df.columns:
            df["Slope"] = pd.to_numeric(df["Slope"], errors="coerce")
            df["Slope"].fillna(df["Slope"].mean(), inplace=True)

        # Encode binary Soil_Type1 if present
        if "Soil_Type1" in df.columns:
            df["Soil_Type1"] = df["Soil_Type1"].replace({"positive": 1, "negative": 0})

        # Separate features
        X = df.drop(columns=['Cover_Type'])
        y = df['Cover_Type']

        '''
        # Standardize numeric features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        '''

        #feature_names = X.columns.tolist()
        return X, y.values
    

# %%
def train_model( X_train, y_train, seed=42):
        model = tree.DecisionTreeClassifier(random_state=seed)
        model.fit(X_train, y_train)
        return model

# %%
df = pd.read_csv("forestCover.csv")
X, y = preprocess(df)

# Optional: SMOTE for balancing 
# sm = SMOTE(random_state=42)
# X, y = sm.fit_resample(X, y)


# %%


param_grid = {
    'criterion': ['gini','entropy','log_loss'],
    'min_samples_leaf': [1,3,5,10,25,50,100],
    'max_depth':[10,20,30,40]
}
dt = tree.DecisionTreeClassifier(random_state=42)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
grid = GridSearchCV(dt, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, return_train_score=True)
grid.fit(X, y)

print("Best parameters:", grid.best_params_)
print("Best cross-validated F1 score: {:.4f}".format(grid.best_score_))


# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
best_tree = tree.DecisionTreeClassifier(**grid.best_params_, random_state=42)
best_tree.fit(X_train, y_train)
y_pred = best_tree.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
balanced_acc = balanced_accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
print(f"Holdout Accuracy: {accuracy:.4f}")
print(f"Holdout Balanced Accuracy: {balanced_acc:.4f}")
print(f"Holdout Precision: {precision:.4f}")
print(f"Holdout Recall: {recall:.4f}")
print(f"Holdout F1 Score: {f1:.4f}")

# %%
#print number of rules

print(best_tree.get_depth())
print(best_tree.get_n_leaves())

# %%
dt_class = tree.DecisionTreeClassifier(**grid.best_params_, random_state=42)
cv_strat = StratifiedKFold(n_splits = 30, shuffle = True, random_state = 42)
scoring = ['accuracy','precision_macro', 'recall_macro','f1_macro']
scores = cross_validate(dt_class, X, y, cv=cv_strat, scoring = scoring)
#print(scores)

# %%
for metric in scoring:
    avg = np.mean(scores[f'test_{metric}'])
    std = np.std(scores[f'test_{metric}'])
    print(f"{metric.capitalize()} - Average: {avg:.4f}, Std Dev: {std:.4f}")

# %%
df_out = pd.DataFrame(scores)
df_out.to_csv('tree_scores.csv', index = False) 

# %%
'''
import matplotlib.pyplot as plt
plt.figure(figsize=(20,10))
tree.plot_tree(best_tree, feature_names=X.columns, class_names=[str(c) for c in np.unique(y)], filled=True)
plt.show()
'''


