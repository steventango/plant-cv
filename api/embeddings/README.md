# Embeddings API

A LitServe-based API for extracting image embeddings using Meta's DINOv3 models.

Default model: `facebook/dinov3-vitb16-pretrain-lvd1689m` (768-dimensional embeddings).

## API Usage

### Request Format

```json
{
  "image_data": "base64_encoded_image_string",
  "embedding_types": ["cls_token"]
}
```

**Parameters:**
- `image_data` (required): Base64-encoded image (JPEG, PNG, etc.), or a list of them for a batch. A list returns a list of results in the same order.
- `embedding_types` (optional, default: `["cls_token"]`): Array of embedding types to extract
  - `"cls_token"`: Returns the CLS token embedding (768-dim vector)
  - `"patch_features"`: Returns all patch feature embeddings (N×768 matrix, where N = number of image patches)
  - Can request one or both: `["cls_token"]`, `["patch_features"]`, or `["cls_token", "patch_features"]`

### Response Format

The response contains one key per requested embedding type:

```json
{
  "cls_token": [0.123, -0.456, ...],
  "patch_features": [[0.123, -0.456, ...], [0.789, 0.012, ...]]
}
```

Patch features have shape `[num_patches, 768]`.

### Example Usage

#### Python

```python
import base64
import requests
from PIL import Image
from io import BytesIO

# Load and encode image
with open("image.jpg", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

# Make request
response = requests.post(
    "http://localhost:8803/predict",
    json={
        "image_data": image_data,
        "embedding_types": ["cls_token", "patch_features"]
    }
)

result = response.json()
cls_embedding = result["cls_token"]
patch_embeddings = result["patch_features"]
print(f"CLS token length: {len(cls_embedding)}")
print(f"Number of patches: {len(patch_embeddings)}")
print(f"Feature dimension: {len(patch_embeddings[0])}")
```

#### cURL

```bash
IMAGE_BASE64=$(base64 -w 0 image.jpg)
curl -X POST http://localhost:8803/predict \
  -H "Content-Type: application/json" \
  -d "{\"image_data\": \"$IMAGE_BASE64\", \"embedding_types\": [\"cls_token\", \"patch_features\"]}"
```

## Development

### Local Setup

1. Install dependencies:
```bash
uv sync --dev
```

2. Run the server:
```bash
uv run python app/main.py
```

### Docker Setup

Build and run with Docker Compose:

```bash
docker compose up --build
```

The API will be available at `http://localhost:8803`.
