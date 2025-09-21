#!/usr/bin/env python3
"""
Test script for the AI Clothing Try-On API

This script demonstrates how to use the API endpoints to generate try-on images.
"""

import requests
import json
from pathlib import Path

# API Configuration
API_BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check...")
    response = requests.get(f"{API_BASE_URL}/health")
    if response.status_code == 200:
        print("✅ Health check passed:", response.json())
    else:
        print("❌ Health check failed:", response.status_code)

def test_try_on_api(person_image_path: str, clothing_urls: list):
    """Test the try-on endpoint"""
    print(f"Testing try-on API with person image: {person_image_path}")
    print(f"Clothing URLs: {clothing_urls}")
    
    # Prepare the request
    with open(person_image_path, 'rb') as f:
        files = {'person_image': f}
        data = {'clothing_urls': ','.join(clothing_urls)}
        
        # Make the API request
        response = requests.post(f"{API_BASE_URL}/try-on", files=files, data=data)
    
    if response.status_code == 200:
        result = response.json()
        print("✅ Try-on generation successful!")
        print(f"Image URL: {result.get('image_url')}")
        print(f"Processing time: {result.get('processing_time', 'N/A')} seconds")
        
        # Download the generated image
        if result.get('image_url'):
            image_response = requests.get(f"{API_BASE_URL}{result['image_url']}")
            if image_response.status_code == 200:
                output_path = f"generated_try_on_{Path(person_image_path).stem}.png"
                with open(output_path, 'wb') as f:
                    f.write(image_response.content)
                print(f"✅ Generated image saved as: {output_path}")
            else:
                print("❌ Failed to download generated image")
    else:
        print("❌ Try-on generation failed:", response.status_code)
        print("Error:", response.text)

def main():
    """Main test function"""
    print("🧪 Testing AI Clothing Try-On API")
    print("=" * 50)
    
    # Test health check
    test_health_check()
    print()
    
    # Example usage - you'll need to provide actual image path and clothing URLs
    # test_try_on_api(
    #     person_image_path="path/to/your/person_image.jpg",
    #     clothing_urls=[
    #         "https://example.com/tshirt.jpg",
    #         "https://example.com/jeans.jpg"
    #     ]
    # )

if __name__ == "__main__":
    main()