from fastapi import FastAPI, File, UploadFile
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
import requests
import json



app = FastAPI()



endpoint = "http://localhost:8501/v1/models/potato:predict"

classe_names = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
 

@app.get("/ping")
async def ping():
    return {"message": "Hello I'am alive!"}

def read_file_as_bytes(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)))
    return image


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_bytes(await file.read())
    image = np.expand_dims(image, axis=0)
    response = requests.post(endpoint, json={"instances": image.tolist()})
    prediction = response.json()["predictions"][0]
    prediction_class = np.argmax(prediction)
    confidence = prediction[prediction_class]
    
    
    return {
        "class": classe_names[prediction_class],
        "confidence": float(confidence)
    }
    

     
    


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)


