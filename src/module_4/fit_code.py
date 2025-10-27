import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))


import json
from datetime import date
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score

from module_4.utils import build_feature_frame, temporal_split

def handler_fit(event, _):
    print("handler fit ok")
    x_train, y_train, x_val, y_val, x_test, y_test = temporal_split()
    print(f"Train shape: {x_train.shape}, Val shape: {x_val.shape}, Test Shape: {x_test.shape}")

    model_parametrisation = event["model_parametrisation"]

    candidate_n_estimators = model_parametrisation.get("candidate_n_estimators", [200, 300, 400])
    candidate_max_depth = model_parametrisation.get("candidate_max_depth", [4,6,8])
    class_weight= model_parametrisation.get("class_weight", "balanced")

    best_model = None
    best_auc = -1.0
    best_params= None

    for n_est in candidate_n_estimators:
        for depth in candidate_max_depth:
            print(f"Training model with n_estimators={n_est}, max_depth={depth}...")
            rf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth= depth,
                class_weight= class_weight)
            
            rf.fit(x_train, y_train)
            print("   -> fit ended")

            y_val_prob = rf.predict_proba(x_val)[:,1]
            auc= roc_auc_score(y_val, y_val_prob)
            print(f"   -> AUC val = {auc:.4f}")

            if auc > best_auc:
                best_auc = auc
                best_model = rf
                best_params = {"n_estimators": n_est, "max_depth": depth}
                print(f"   -> Best new model: {best_params} with AUC {best_auc:.4f}")

    final_model = best_model
    y_test_prob = final_model.predict_proba(x_test)[:,1]
    test_auc = roc_auc_score(y_test, y_test_prob)

    today_str = date.today().strftime("%Y_%m_%d-%H%H%M%S")
    model_name = f"push_{today_str}"
    model_dir = Path(__file__).resolve().parent/ "models"
    model_dir.mkdir(exist_ok=True)
    model_path= model_dir/f"{model_name}.pkl"

    joblib.dump(final_model, model_path)

    return{
            "statusCode": "200",
            "body":json.dumps({
                "model_name": model_name,
                "model_path": str(model_path),
                "best_params": best_params,
                "val_auc": best_auc,
                "test_auc": test_auc
            })

        }
    
def main():
    fake_event = {
        "model_parametrisation":{
            "candidate_n_estimators":[200,300,400],
            "candidate_max_depth":[4,6,8],
            "class_weight": "balanced"
                    }
                }
    result = handler_fit(fake_event, None)
    print(result)

if __name__ == "__main__":
    print("Running")
    main()
