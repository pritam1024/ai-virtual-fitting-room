#!/usr/bin/env python3
"""Test script to verify Google Imagen integration works."""

import os
import tempfile
import json
from pathlib import Path

# Google Cloud imports
import vertexai
from vertexai.preview.vision_models import ImageGenerationModel
from google.oauth2 import service_account

def setup_vertex_ai(credentials_json: str, project_id: str = None, location: str = "us-central1"):
    """Setup Vertex AI with service account credentials"""
    try:
        if credentials_json.startswith("{"):
            # JSON string credentials
            credentials_info = json.loads(credentials_json)
            credentials = service_account.Credentials.from_service_account_info(credentials_info)
            if not project_id:
                project_id = credentials_info.get("project_id")
        
        vertexai.init(
            project=project_id,
            location=location,
            credentials=credentials
        )
        return True, project_id
    except Exception as e:
        return False, str(e)

def test_imagen_generation():
    """Test basic imagen generation"""
    try:
        model = ImageGenerationModel.from_pretrained("imagen-3.0-fast-generate")
        print("✓ Imagen model loaded successfully")
        
        # Simple test generation
        response = model.generate_images(
            prompt="A photorealistic image of a person wearing a blue shirt on a white background",
            number_of_images=1,
            safety_filter_level="block_few",
            person_generation="allow_adult",
        )
        
        if response.images:
            print("✓ Image generation successful")
            # Save test image
            out_path = Path(tempfile.gettempdir()) / "test_imagen_output.png"
            response.images[0].save(str(out_path))
            print(f"✓ Test image saved to: {out_path}")
            return True
        else:
            print("✗ No images generated")
            return False
            
    except Exception as e:
        print(f"✗ Error testing imagen generation: {e}")
        return False

if __name__ == "__main__":
    print("Testing Google Imagen integration...")
    
    # Check for credentials
    google_credentials = os.getenv("GOOGLE_CLOUD_CREDENTIALS")
    if not google_credentials:
        print("✗ GOOGLE_CLOUD_CREDENTIALS environment variable not set")
        print("Please set it with your service account JSON credentials")
        exit(1)
    
    # Setup Vertex AI
    success, result = setup_vertex_ai(google_credentials)
    if not success:
        print(f"✗ Failed to setup Vertex AI: {result}")
        exit(1)
    
    print(f"✓ Vertex AI setup successful for project: {result}")
    
    # Test imagen generation
    if test_imagen_generation():
        print("✓ All tests passed! Google Imagen integration is working.")
    else:
        print("✗ Tests failed. Check your credentials and quota.")