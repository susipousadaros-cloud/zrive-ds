import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import pandas as pd
import joblib
from module_4.utils import features, build_feature_frame

def load_latest_model():
    model_dir= Path(__file__).resolve().parent / "models"
    model_files=sorted(model_dir.glob("*.pkl"))
    if not model_files:
        raise FileNotFoundError("No files")
    return joblib.load(model_files[-1])

def handler_predict(event,_):
    model= load_latest_model()
    raw_users_dict = json.loads(event["users"])
    data_to_predict = pd.DataFrame.from_dict(json.loads(event["users"]))
    predictions= model.predict_proba(data_to_predict)[:,1]
    result = dict(zip(data_to_predict.index, predictions))
    
    return{
        "statusCode": "200",
        "body": json.dumps({"prediction": {"dict of predictions"}})
    }

if __name__ == "__main__":
    fake_event = {
        "users": json.dumps({
        "user_1": {"ordered_before": 1, "abandoned_before": 0, "global_popularity": 0.8, "set_as_regular": 1},
        "user_2": {"ordered_before": 0, "abandoned_before": 1, "global_popularity": 0.3, "set_as_regular": 0}
        })
    }
    
    result=handler_predict(fake_event, None)
    print(result)
    
    