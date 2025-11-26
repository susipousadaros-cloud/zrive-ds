import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import time

from src.module_6.src.basket_model.basket_model import BasketModel
from src.module_6.src.basket_model.feature_store import FeatureStore
from src.exceptions import UserNotFoundException, PredictionException

app = FastAPI()

METRICS_FILE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "metrics.txt")
)

def log_metric (message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp} | {message}\n"
    with open(METRICS_FILE, "a") as f:
        f.write(line)

model = BasketModel()
feature_store = FeatureStore()

class PredictInput(BaseModel):
    user_id: str
    
@app.get("/")
async def read_root():
    log_metric("endpoint=/ | event=hit")
    return {"message": "Hello, World!"}

@app.get("/status")
async def get_status():
    log_metric("endpoint=/status | event=hit")
    return {"status": "ok"}

@app.post("/predict")
async def predict_price(data: PredictInput):
    user_id= data.user_id
    start_time = time.monotonic()
    
    try: 
        features= feature_store.get_features(user_id)
    except UserNotFoundException:
        latency = (time.monotonic()-start_time)*1000
        log_metric(f"endpoint=/predict | user_id={user_id} | event=user_not_found | latency_ms={latency:.2f}")
        raise HTTPException(status_code=404, detail="User features not found")
    
    try: 
        prediction = model.predict(features)
    except PredictionException:
        latency = (time.monotonic()-start_time)*1000
        log_metric(f"endpoint=/predict | user_id={user_id} | event=model_error | latency_ms={latency:.2f}")
        raise HTTPException(status_code=500, detail="Model inference error")
    
    latency = (time.monotonic()-start_time)*1000
    pred = float(prediction[0]) if hasattr(prediction, "__len__") else float(prediction)
    
    log_metric(
        f"endpoint=/predict | user_id={user_id} | event=success | "
        f"prediction={pred:.4f} | latency_ms={latency:.2f}"
    )
    
    return {"user_id": user_id, "prediction": pred}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)