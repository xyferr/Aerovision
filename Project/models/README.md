# AeroVision Models Directory

This directory is for storing trained model weights.

## Expected Files

When you train the model, save the weights here:

- `aerovision_model.h5` - Full model weights (Keras)
- `aerovision_model/` - SavedModel format (TensorFlow)
- `cnn_backbone.h5` - CNN feature extractor weights
- `attention_weights.h5` - Attention layer weights

## Loading Models

Update `backend/ml_pipeline.py` to load models from this directory:

```python
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'aerovision_model.h5')
self.model = tf.keras.models.load_model(model_path)
```
