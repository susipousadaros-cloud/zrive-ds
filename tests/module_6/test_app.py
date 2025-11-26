from fastapi.testclient import TestClient
from src.module_6.app import app

client = TestClient(app)

def test_status_ok():
    response = client.get("/status")
    assert response.status_code == 200
    assert response.json() == {"status":"ok"}
    

def test_predict_not_found_user():
    response= client.post("/predict", json={"user_id": "9e98q2"})
    assert response.status_code == 404
    
def test_predict_success():
    valid_user_id = "01284644755d542fa5a055ef50f8891da6c46e7cb96d604f1d611236ed2fd9f3f9ff8d079b09e29c5b6d7c8dbaafd2b3a54973949ad259e3d1dce5b8b469a1eb"
    response = client.post("/predict", json={"user_id": valid_user_id})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data


    