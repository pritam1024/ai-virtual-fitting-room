# AI Clothing Try-On API

A REST API that allows users to upload their photo and provide clothing URLs to generate realistic try-on images using Google's Gemini 2.5 Flash Image model.

## Features

- 🖼️ **Upload Person Image**: Support for multiple image formats (JPG, PNG, WebP, AVIF, etc.)
- 🔗 **Clothing URLs**: Provide up to 4 clothing item URLs
- 🤖 **AI-Powered**: Uses GPT-4o for image classification and Gemini 2.5 Flash Image for generation
- ⚡ **Fast Processing**: Returns processing time metrics
- 🌐 **REST API**: Easy integration with any application
- 📄 **OpenAPI Docs**: Auto-generated documentation

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install fastapi uvicorn[standard] google-generativeai

# Or install from requirements.txt
pip install -r requirements.txt
```

### 2. Environment Setup

Create a `.env` file with your API keys:

```bash
# OpenAI API Key - Get from https://platform.openai.com/api-keys
OPENAI_API_KEY=your_openai_api_key_here

# Google AI Studio API Key - Get from https://aistudio.google.com/app/apikey  
GOOGLE_AI_API_KEY=your_google_ai_studio_api_key_here
```

### 3. Start the API Server

```bash
# Start the server
python api.py

# Or using uvicorn directly
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://localhost:8000`

### 4. API Documentation

Visit `http://localhost:8000/docs` for interactive API documentation (Swagger UI).

## API Endpoints

### `POST /try-on`

Generate a try-on image by uploading a person's photo and providing clothing URLs.

**Parameters:**
- `person_image` (file): The person's photo (required)
- `clothing_urls` (string): Comma-separated clothing image URLs, max 4 items (required)

**Response:**
```json
{
  "success": true,
  "image_url": "/generated-image/try_on_abc123.png",
  "processing_time": 15.2
}
```

### `GET /generated-image/{image_name}`

Retrieve a generated try-on image.

### `GET /health`

Health check endpoint.

## Usage Examples

### cURL

```bash
curl -X POST "http://localhost:8000/try-on" \
  -H "Content-Type: multipart/form-data" \
  -F "person_image=@person.jpg" \
  -F "clothing_urls=https://example.com/tshirt.jpg,https://example.com/jeans.jpg"
```

### Python

```python
import requests

# Upload person image and clothing URLs
with open('person.jpg', 'rb') as f:
    files = {'person_image': f}
    data = {
        'clothing_urls': 'https://example.com/tshirt.jpg,https://example.com/jeans.jpg'
    }
    
    response = requests.post('http://localhost:8000/try-on', files=files, data=data)
    result = response.json()
    
    if result['success']:
        print(f"Generated image: {result['image_url']}")
        print(f"Processing time: {result['processing_time']} seconds")
    else:
        print(f"Error: {result['error']}")
```

### JavaScript/Fetch

```javascript
const formData = new FormData();
formData.append('person_image', personImageFile);
formData.append('clothing_urls', 'https://example.com/tshirt.jpg,https://example.com/jeans.jpg');

fetch('http://localhost:8000/try-on', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => {
    if (data.success) {
        console.log('Generated image:', data.image_url);
        console.log('Processing time:', data.processing_time);
    } else {
        console.error('Error:', data.error);
    }
});
```

## Technical Details

### Image Processing Pipeline

1. **Upload Validation**: Validates uploaded person image format
2. **Image Classification**: Uses GPT-4o to verify person and clothing items
3. **Image Download**: Downloads clothing images from provided URLs
4. **Format Conversion**: Converts all images to PNG for processing
5. **AI Generation**: Uses Gemini 2.5 Flash Image to generate try-on result
6. **Response**: Returns generated image URL and processing metrics

### Supported Image Formats

- **Input**: JPG, JPEG, PNG, WebP, AVIF, BMP, GIF
- **Output**: PNG format for optimal quality

### Rate Limits

- Maximum 4 clothing items per request
- File size limits depend on your hosting environment
- API rate limits depend on your Google AI Studio and OpenAI quotas

### Error Handling

The API provides detailed error messages for common issues:
- Invalid image formats
- Missing person in uploaded image
- Invalid clothing URLs
- API key configuration errors
- Network connectivity issues

## Deployment

### Production Deployment

For production, consider:

1. **File Storage**: Use cloud storage (AWS S3, Google Cloud Storage) instead of local temp files
2. **Authentication**: Add API key authentication for access control
3. **Rate Limiting**: Implement rate limiting to prevent abuse
4. **Monitoring**: Add logging and monitoring for performance tracking
5. **CDN**: Use a CDN to serve generated images efficiently

### Docker Deployment

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Testing

Use the provided test script:

```bash
python test_api.py
```

## Troubleshooting

### Common Issues

1. **API Keys Not Found**: Ensure `.env` file is in the correct directory with valid keys
2. **Image Download Errors**: Check clothing URLs are accessible and contain valid images
3. **Generation Failures**: Verify images contain clear persons and clothing items
4. **Slow Performance**: Processing time depends on image sizes and AI model response times

### Debug Mode

Enable debug logging by setting the log level:

```bash
uvicorn api:app --log-level debug
```

## License

This project is for educational and research purposes. Please ensure you have proper rights to use any images processed through this API.