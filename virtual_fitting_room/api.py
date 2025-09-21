import os
import base64
import tempfile
import uuid
import time
from pathlib import Path
import json
import requests
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import uvicorn

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If python-dotenv is not installed, try to load manually
    env_file = Path(__file__).parent / '.env'
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                if line.strip() and not line.startswith('#') and '=' in line:
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.output_parsers import PydanticOutputParser

# Enable AVIF support
try:
    import pillow_avif
except ImportError:
    pass

# Google AI Studio imports for image generation
try:
    from google import genai
    from google.genai import types
    from PIL import Image
    from io import BytesIO
    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False

# Initialize FastAPI app
app = FastAPI(
    title="AI Clothing Try-On API",
    description="Upload your photo and clothing URLs to generate try-on images using Gemini 2.5 Flash Image",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for API
class Person(BaseModel):
    is_person: bool = Field(..., description="Whether the first image contains a person")
    description: str = Field(..., description="Description of the person in the image")

class ClothingItem(BaseModel):
    is_clothing: bool = Field(..., description="Whether this image is a clothing item")
    clothing_type: str = Field(..., description="Type of clothing (e.g. shirt, pants)")

class TryOnRequest(BaseModel):
    clothing_urls: List[str] = Field(..., description="URLs of clothing items (max 4)")

class TryOnResponse(BaseModel):
    success: bool
    image_url: Optional[str] = None
    error: Optional[str] = None
    processing_time: Optional[float] = None

# Helper functions
def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()

def classify_person(image_path: Path, llm: ChatOpenAI) -> Person:
    person_parser = PydanticOutputParser(pydantic_object=Person)
    person_prompt = f"""
    You are a vision assistant. Check if the provided image shows a person.
    If so, describe the person in the image in one sentence.
    Return EXACTLY one JSON object matching this schema:
    {person_parser.get_format_instructions()}
    """.strip()
    
    msgs = [
        SystemMessage(content=person_prompt),
        HumanMessage(content=[
            {"type": "text", "text": "Does the image show a person?"},
            {"type": "image", "source_type": "base64", "data": encode_image(image_path), "mime_type": "image/png"},
        ])
    ]
    structured = llm.with_structured_output(Person)
    for _ in range(3):
        res = structured.invoke(msgs)
        if res.is_person and res.description:
            return res
    return res

def classify_clothing(image_path: Path, llm: ChatOpenAI) -> ClothingItem:
    cloth_parser = PydanticOutputParser(pydantic_object=ClothingItem)
    cloth_prompt = f"""
    You are a vision assistant. Check if the provided image shows a clothing item.
    If so, return type of the clothing item.
    Return EXACTLY one JSON object matching this schema:
    {cloth_parser.get_format_instructions()}
    """.strip()
    
    msgs = [
        SystemMessage(content=cloth_prompt),
        HumanMessage(content=[
            {"type": "text", "text": "Does the image show a clothing item?"},
            {"type": "image", "source_type": "base64", "data": encode_image(image_path), "mime_type": "image/png"},
        ])
    ]
    structured = llm.with_structured_output(ClothingItem)
    for _ in range(3):
        res = structured.invoke(msgs)
        if res.is_clothing and res.clothing_type:
            return res
    return res

def ensure_png(image_path):
    try:
        if not image_path or not Path(image_path).exists():
            return None
            
        ext = Path(image_path).suffix.lower()
        if ext in [".png"]:
            return image_path
        
        # Try to open and convert the image
        try:
            img = Image.open(image_path)
            
            # Convert RGBA to RGB if necessary (for formats like AVIF with transparency)
            if img.mode in ('RGBA', 'LA', 'P'):
                # Create a white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            png_path = str(Path(tempfile.gettempdir()) / f"{uuid.uuid4().hex}.png")
            img.save(png_path, format="PNG")
            return png_path
            
        except Exception as img_error:
            print(f"Image conversion error for {image_path}: {img_error}")
            return None
            
    except Exception as e:
        print(f"General error in ensure_png for {image_path}: {e}")
        return None

def download_image_from_url(url: str) -> str:
    """Download image from URL and save to temp file"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Save to temp file
        temp_path = Path(tempfile.gettempdir()) / f"downloaded_{uuid.uuid4().hex}.jpg"
        with open(temp_path, 'wb') as f:
            f.write(response.content)
        
        return str(temp_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error downloading image from URL {url}: {str(e)}")

def generate_try_on_image(person_image_path: str, clothing_urls: List[str]) -> tuple:
    """Generate try-on image using Gemini 2.5 Flash Image"""
    start_time = time.time()
    
    # Validate API keys
    openai_api_key = os.getenv("OPENAI_API_KEY")
    google_ai_key = os.getenv("GOOGLE_AI_API_KEY")
    
    if not openai_api_key:
        return None, "OpenAI API key not set. Please set OPENAI_API_KEY in your environment."
    
    if not google_ai_key:
        return None, "Google AI Studio API key not set. Please set GOOGLE_AI_API_KEY in your environment."

    # Setup clients
    llm = ChatOpenAI(model_name="gpt-4o", openai_api_key=openai_api_key)
    
    if not GOOGLE_AI_AVAILABLE:
        return None, "Google Gemini library not available. Please install google-generativeai package."
    
    try:
        gemini_client = genai.Client(api_key=google_ai_key)
    except Exception as e:
        return None, f"Error setting up Google Gemini client: {str(e)}"

    # Convert person image to PNG
    person_png = ensure_png(person_image_path)
    if not person_png:
        return None, "Error converting person image to PNG format."
    
    # Classify person
    person = classify_person(Path(person_png), llm)
    if not person.is_person:
        return None, "The uploaded image does not contain a person."
    
    # Download and process clothing images
    clothing_results = []
    clothing_pngs = []
    
    for url in clothing_urls:
        try:
            # Download clothing image
            clothing_path = download_image_from_url(url)
            clothing_png = ensure_png(clothing_path)
            
            if not clothing_png:
                continue
                
            # Classify clothing
            item = classify_clothing(Path(clothing_png), llm)
            if item.is_clothing:
                clothing_results.append(item)
                clothing_pngs.append(clothing_png)
            
            # Clean up downloaded file
            if Path(clothing_path).exists():
                Path(clothing_path).unlink()
                
        except Exception as e:
            print(f"Error processing clothing URL {url}: {e}")
            continue
    
    if not clothing_results:
        return None, "No valid clothing items found in the provided URLs."
    
    # Generate prompt
    types = [c.clothing_type for c in clothing_results]
    clothing_descriptions = [f"{clothing_type}" for clothing_type in types]
    
    prompt_text = (
        f"Create a photorealistic image showing the person from the first image "
        f"wearing the clothing items from the other images: {', '.join(clothing_descriptions)}. "
        f"The person should look natural wearing these clothes, with proper fit and realistic lighting. "
        f"Professional photography style on a clean background."
    )
    
    try:
        # Prepare content list with prompt and images
        content_list = [prompt_text]
        
        # Add person image
        person_image = Image.open(person_png)
        content_list.append(person_image)
        
        # Add clothing images
        for clothing_path in clothing_pngs:
            clothing_image = Image.open(clothing_path)
            content_list.append(clothing_image)
        
        # Generate image using Gemini 2.5 Flash Image
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=content_list,
        )
        
        # Process response to extract generated image
        for part in response.candidates[0].content.parts:
            if part.inline_data is not None:
                # Save generated image
                generated_image = Image.open(BytesIO(part.inline_data.data))
                out_path = Path(tempfile.gettempdir()) / f"try_on_{uuid.uuid4().hex}.png"
                generated_image.save(str(out_path), format="PNG")
                
                # Clean up temporary files
                for temp_file in [person_png] + clothing_pngs:
                    if Path(temp_file).exists():
                        Path(temp_file).unlink()
                
                processing_time = time.time() - start_time
                return str(out_path), None, processing_time
        
        return None, "No image was generated in the response."
        
    except Exception as e:
        return None, f"Error generating image with Gemini: {str(e)}"

# API Endpoints
@app.get("/")
async def root():
    return {
        "message": "AI Clothing Try-On API",
        "endpoints": {
            "POST /try-on": "Upload person image and clothing URLs for try-on generation",
            "GET /health": "Health check endpoint"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": time.time()}

@app.post("/try-on", response_model=TryOnResponse)
async def create_try_on(
    person_image: UploadFile = File(..., description="Person's photo"),
    clothing_urls: str = Form(..., description="Comma-separated clothing image URLs (max 4)")
):
    """
    Create a try-on image by uploading a person's photo and providing clothing URLs.
    
    - **person_image**: Upload the person's photo (supported formats: jpg, jpeg, png, webp, avif, bmp, gif)
    - **clothing_urls**: Comma-separated list of clothing image URLs (maximum 4 items)
    """
    try:
        # Parse clothing URLs
        url_list = [url.strip() for url in clothing_urls.split(',') if url.strip()]
        
        if len(url_list) > 4:
            raise HTTPException(status_code=400, detail="Maximum 4 clothing items allowed")
        
        if not url_list:
            raise HTTPException(status_code=400, detail="At least one clothing URL must be provided")
        
        # Save uploaded person image
        person_temp_path = Path(tempfile.gettempdir()) / f"person_{uuid.uuid4().hex}_{person_image.filename}"
        with open(person_temp_path, "wb") as buffer:
            content = await person_image.read()
            buffer.write(content)
        
        # Generate try-on image
        result = generate_try_on_image(str(person_temp_path), url_list)
        
        # Clean up uploaded file
        if person_temp_path.exists():
            person_temp_path.unlink()
        
        if len(result) == 3:
            output_path, error, processing_time = result
        else:
            output_path, error = result
            processing_time = None
        
        if error:
            return TryOnResponse(success=False, error=error)
        
        # Return the generated image path (in a real deployment, you'd want to serve this via a CDN or static file server)
        return TryOnResponse(
            success=True, 
            image_url=f"/generated-image/{Path(output_path).name}",
            processing_time=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        return TryOnResponse(success=False, error=f"Unexpected error: {str(e)}")

@app.get("/generated-image/{image_name}")
async def get_generated_image(image_name: str):
    """Serve generated images"""
    image_path = Path(tempfile.gettempdir()) / image_name
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(
        path=str(image_path),
        media_type="image/png",
        filename=image_name
    )

if __name__ == "__main__":
    uvicorn.run(
        "api:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )