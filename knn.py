from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score
from imblearn.over_sampling import SMOTE
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score



class FastKNNModel:
    def __init__(self, df, target="Cover_Type", num_runs=None, max_train_size=10000):
        self.df = df
        self.target = target
        #self.n_neighbors_list = n_neighbors_list or [3, 5, 11, 21]
        self.num_runs = num_runs  or 30
        self.max_train_size = max_train_size
        self.feature_names = None

    def _preprocess(self):
        df = self.df.copy()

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
        X = df.drop(columns=[self.target])
        y = df[self.target]

        # Standardize numeric features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        self.feature_names = X.columns.tolist()
        return X_scaled, y.values
    
    def _forward_selection(self, X, y, max_features=5):
        selected_features = []
        remaining_features = list(range(X.shape[1]))
        best_score = 0

        for _ in range(max_features):
            scores = []
            for feature in remaining_features:
                current_features = selected_features + [feature]
                lr = LinearRegression()
                lr.fit(X[:, current_features], y)
                preds = lr.predict(X[:, current_features])
                score = r2_score(y, preds)
                scores.append((score, feature))

            scores.sort(reverse=True)
            best_new_score, best_new_feature = scores[0]

            if best_new_score > best_score:
                selected_features.append(best_new_feature)
                remaining_features.remove(best_new_feature)
                best_score = best_new_score
            else:
                break

        # Return feature names instead of indices
        return [self.feature_names[i] for i in selected_features]

    def run(self):
        X, y = self._preprocess()
        '''
        features = self._forward_selection(X, y,max_features=30)
        print("Final selected features:", features)
        idxs = [self.feature_names.index(f) for f in features]
        X = X[:, idxs]
        '''

        

        '''
        # Balance with SMOTE
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        '''

        '''
        # Downsample to speed up training
        if len(X_train) > self.max_train_size:
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=self.max_train_size, stratify=y_train, random_state=42
            )

        print(f"Training size: {len(y_train)}")
        '''

        results = []
        for r in range(self.num_runs):
            k=3
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=r
            )
            knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)  # use all CPUs
            knn.fit(X_train, y_train)
            y_pred = knn.predict(X_test)
            print(f"Results for k={k}:", accuracy_score(y_test, y_pred))

            results.append({
                "run": r,
                "k": k,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, average="macro"),
                "recall": recall_score(y_test, y_pred, average="macro"),
                "f1": f1_score(y_test, y_pred, average="macro")
            })

        # Print summary
        result_avg = np.mean([list(res.values())[2:] for res in results], axis=0)
        result_std = np.std([list(res.values())[2:] for res in results], axis=0)
        print("\nAverage Results over runs:", result_avg, "±", result_std)
        '''
        for res in results:
            print(f"k={res['k']} | "
                  f"Acc={res['accuracy']:.4f}, "
                  f"Prec={res['precision']:.4f}, "
                  f"Rec={res['recall']:.4f}, "
                  f"F1={res['f1']:.4f}")
        '''
        return results
    
    def run2(self):
        X, y = self._preprocess()

        # Hyperparameter grid
        param_grid = {
            "n_neighbors": [3],
            "metric": ["euclidean"],
            'weights':["uniform"]
        }

        # Split data for tuning
        X_tune, X_eval, y_tune, y_eval = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        # Simple train-test split tuning instead of GridSearchCV with CV
        best_params = []
        best_score = 0
        
        print("🔧 Tuning hyperparameters with train-test split...")
        for n_neighbors in param_grid["n_neighbors"]:
            for metric in param_grid["metric"]:
                for weights in param_grid["weights"]:
                    print(n_neighbors, ' ', metric, ' ', weights)
                    # Further split tuning data for validation
                    X_train_tune, X_val_tune, y_train_tune, y_val_tune = train_test_split(
                        X_tune, y_tune, test_size=0.3, stratify=y_tune, random_state=42
                    )
                    
                    model = KNeighborsClassifier(
                        n_neighbors=n_neighbors,
                        metric=metric,
                        weights=weights,
                        n_jobs=-1
                    )
                    model.fit(X_train_tune, y_train_tune)
                    y_pred_tune = model.predict(X_val_tune)
                    score = f1_score(y_val_tune, y_pred_tune, average="macro")
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            "n_neighbors": n_neighbors,
                            "metric": metric,
                            "weights": weights
                        }
        
        print(f"🔧 Best Parameters: {best_params}")
        print(f"🔧 Best Validation Score: {best_score:.4f}")
    
        # Evaluate best model with 30 random train-test splits
        metrics = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": []
        }

        print("\n📊 Evaluating best model with 30 train-test splits...")
        for i in range(30):
            X_train, X_test, y_train, y_test = train_test_split(
                X_eval, y_eval, test_size=0.3, stratify=y_eval, random_state=i
            )

            model = KNeighborsClassifier(
                n_neighbors=best_params["n_neighbors"],
                metric=best_params["metric"],
                weights=best_params["weights"],
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics["accuracy"].append(accuracy_score(y_test, y_pred))
            metrics["precision"].append(precision_score(y_test, y_pred, average="macro"))
            metrics["recall"].append(recall_score(y_test, y_pred, average="macro"))
            metrics["f1"].append(f1_score(y_test, y_pred, average="macro"))

        # Report mean ± std
        print("\n📊 Final Macro-Averaged Metrics over 30 train-test splits:")
        for metric in metrics:
            mean = np.mean(metrics[metric])
            std = np.std(metrics[metric])
            print(f"{metric.capitalize()}: {mean:.4f} ± {std:.4f}")
            
        return metrics


if __name__ == "__main__":
    df = pd.read_csv("forestCover.csv")
    model = FastKNNModel(df, num_runs = 30, max_train_size=750000)
    metrics = model.run2()
    df_out = pd.DataFrame(metrics)
    df_out.to_csv('knn_scores.csv', index = False) 