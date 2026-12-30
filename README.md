# Train Front Detection with a CNN

A Flask API that checks whether an image shows the front of a train, using a trained convolutional neural network.

## Getting started

```bash
git clone https://github.com/maruf119459/train_front_detection_by_cnn.git
cd train_front_detection_by_cnn
pip install -r requirements.txt
python app.py
```

The API runs at `http://localhost:5000`.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Check that the API is running |
| POST | `/predict` | Classify an image sent in the form field `image` |

```bash
curl -X POST -F "image=@photo.jpg" http://localhost:5000/predict
```

```json
{ "prediction": "train", "confidence": 0.97 }
```

`prediction` is `train` or `not_train`. `confidence` is the model's score for `train`, from 0 to 1, so a low value means the image is probably not a train.

## How it works

1. The image is converted to RGB and resized to 180 × 180.
2. Pixel values are scaled to between 0 and 1.
3. The model returns one score. Above 0.5 is `train`.

## Files

```text
app.py              Flask API
train_detector.h5   Trained Keras model
requirements.txt    Python packages
```

**Built with:** Python, TensorFlow, Keras, Flask, Pillow

## Author

**Md. Mohiuddin Maruf** · [GitHub](https://github.com/maruf119459)
