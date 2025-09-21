import os
import base64
import tempfile
import uuid
import time
from pathlib import Path
import json
import requests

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

import gradio as gr
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.output_parsers import PydanticOutputParser
from openai import OpenAI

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

# Step 2: Define Structured Output Schemas & Prompts
class Person(BaseModel):
    is_person: bool = Field(..., description="Whether the first image contains a person")
    description: str = Field(..., description="Description of the person in the image")

person_parser = PydanticOutputParser(pydantic_object=Person)
person_prompt = f"""
You are a vision assistant. Check if the provided image shows a person.
If so, describe the person in the image in one sentence.
Return EXACTLY one JSON object matching this schema:
{person_parser.get_format_instructions()}
""".strip()

class ClothingItem(BaseModel):
    is_clothing: bool = Field(..., description="Whether this image is a clothing item")
    clothing_type: str = Field(..., description="Type of clothing (e.g. shirt, pants)")

cloth_parser = PydanticOutputParser(pydantic_object=ClothingItem)
cloth_prompt = f"""
You are a vision assistant. Check if the provided image shows a clothing item.
If so, return type of the clothing item.
Return EXACTLY one JSON object matching this schema:
{cloth_parser.get_format_instructions()}
""".strip()

# Step 3: Helper Functions
def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()

def classify_person(image_path: Path, llm: ChatOpenAI) -> Person:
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

# Step 4: API Key Validation (kept for potential future use)
def check_api_key(api_key: str):
    try:
        client = OpenAI(api_key=api_key)
        client.models.list()
        os.environ["OPENAI_API_KEY"] = api_key
        return True, "API key valid!"
    except Exception:
        return False, "Invalid API key"

def check_gemini_key(api_key: str):
    try:
        if not api_key or not api_key.strip():
            return False, "Please provide a Google AI Studio API key"
        
        if not api_key.startswith("AIza"):
            return False, "Invalid format. Google AI Studio API keys start with 'AIza'"
        
        # Test the API key by making a simple request
        if GOOGLE_AI_AVAILABLE:
            genai.configure(api_key=api_key)
            # Try to list models to validate the key
            try:
                models = list(genai.list_models())
                os.environ["GOOGLE_AI_API_KEY"] = api_key
                return True, f"Google AI Studio API key validated! Found {len(models)} available models."
            except Exception as e:
                return False, f"API key validation failed: {str(e)}"
        else:
            # Store the key even if we can't validate it immediately
            os.environ["GOOGLE_AI_API_KEY"] = api_key
            return True, "Google AI Studio API key set (validation skipped - install google-generativeai for validation)"
        
    except Exception as e:
        return False, f"Error validating API key: {str(e)}"

def setup_google_ai(api_key: str):
    """Setup Google AI Studio with API key"""
    try:
        if not api_key:
            return False, "Google AI Studio API key not provided"
        
        if GOOGLE_AI_AVAILABLE:
            genai.configure(api_key=api_key)
            return True, "Google AI Studio configured successfully"
        else:
            return False, "google-generativeai package not installed. Please install it to use Google AI Studio."
            
    except Exception as e:
        return False, f"Setup error: {str(e)}"

# Step 5: Image Generation
def generate_composite(person_fp: str, clothing_fps: list[str]):
    if len(clothing_fps) > 4:
        return None, "Please upload no more than 4 clothing items."

    openai_api_key = os.getenv("OPENAI_API_KEY")
    google_ai_key = os.getenv("GOOGLE_AI_API_KEY")
    
    if not openai_api_key:
        return None, "OpenAI API key not set. Please set OPENAI_API_KEY in your environment."
    
    if not google_ai_key:
        return None, "Google AI Studio API key not set. Please set GOOGLE_AI_API_KEY in your environment."

    # Setup OpenAI for classification and Google Gemini for image generation
    llm = ChatOpenAI(model_name="gpt-4o", openai_api_key=openai_api_key)
    
    # Setup Google Gemini client for image generation
    if not GOOGLE_AI_AVAILABLE:
        return None, "Google Gemini library not available. Please install google-generativeai package."
    
    try:
        gemini_client = genai.Client(api_key=google_ai_key)
    except Exception as e:
        return None, f"Error setting up Google Gemini client: {str(e)}"

    from PIL import Image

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

    # Convert person image to PNG first
    person_png = ensure_png(person_fp)
    if not person_png:
        file_ext = Path(person_fp).suffix.lower() if person_fp else "unknown"
        supported_formats = "Supported formats: .jpg, .jpeg, .png, .webp, .avif, .bmp, .gif"
        return None, f"Error converting person image to PNG format (format: {file_ext}). {supported_formats}"
    
    person = classify_person(Path(person_png), llm)
    if not person.is_person:
        return None, "The first image does not contain a person."
    print(person)
    # Convert all clothing images to PNG first
    clothing_results, invalid = [], []
    clothing_pngs = []
    for fp in clothing_fps:
        fp_png = ensure_png(fp)
        if not fp_png:
            file_ext = Path(fp).suffix.lower()
            invalid.append(f"{Path(fp).name} (format: {file_ext}, conversion failed)")
            continue
        item = classify_clothing(Path(fp_png), llm)
        print(item)
        if item.is_clothing:
            clothing_results.append(item)
            clothing_pngs.append(fp_png)
        else:
            invalid.append(f"{Path(fp).name} (not recognized as clothing)")
    if invalid:
        supported_formats = "Supported formats: .jpg, .jpeg, .png, .webp, .avif, .bmp, .gif"
        return None, f"These files couldn't be processed: {', '.join(invalid)}. {supported_formats}"

    types = [c.clothing_type for c in clothing_results]
    
    # Create a detailed prompt for Gemini image generation with input images
    clothing_descriptions = []
    for i, (clothing_type, clothing_path) in enumerate(zip(types, clothing_pngs)):
        clothing_descriptions.append(f"{clothing_type}")
    
    prompt_text = (
        f"Create a photorealistic image showing the person from the first image "
        f"wearing the clothing items from the other images: {', '.join(clothing_descriptions)}. "
        f"The person should look natural wearing these clothes, with proper fit and realistic lighting. "
        f"Professional photography style on a clean background."
    )
    
    try:
        # Prepare the content list with prompt and images
        content_list = [prompt_text]
        
        # Add the person image
        try:
            person_image = Image.open(person_png)
            content_list.append(person_image)
        except Exception as img_error:
            return None, f"Error loading person image: {str(img_error)}"
        
        # Add all clothing images
        for clothing_path in clothing_pngs:
            try:
                clothing_image = Image.open(clothing_path)
                content_list.append(clothing_image)
            except Exception as img_error:
                return None, f"Error loading clothing image {clothing_path}: {str(img_error)}"
        
        # Generate image using Gemini 2.5 Flash Image
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=content_list,
        )
        
        # Process the response to extract generated image
        for part in response.candidates[0].content.parts:
            if part.inline_data is not None:
                # Save the generated image
                try:
                    generated_image = Image.open(BytesIO(part.inline_data.data))
                    out_path = Path(tempfile.gettempdir()) / f"composite_{uuid.uuid4().hex}.png"
                    generated_image.save(str(out_path), format="PNG")
                    
                    # Verify the file was created
                    if out_path.exists() and out_path.stat().st_size > 0:
                        return str(out_path), ""
                    else:
                        raise Exception("Generated image file is empty")
                        
                except Exception as save_error:
                    return None, f"Error saving generated image: {str(save_error)}"
        
        # If no image was generated, return an error
        return None, "No image was generated in the response"
        
    except Exception as e:
        return None, f"Error generating image with Gemini: {str(e)}"

def download_image_with_retry(image_url):
    """Helper function to download image with retry logic"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            image_response = requests.get(
                image_url, 
                timeout=30, 
                headers=headers,
                stream=True
            )
            image_response.raise_for_status()
            
            out_path = Path(tempfile.gettempdir()) / f"composite_{uuid.uuid4().hex}.png"
            with open(out_path, 'wb') as f:
                for chunk in image_response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            if out_path.exists() and out_path.stat().st_size > 0:
                return str(out_path), ""
            else:
                raise Exception("Downloaded file is empty")
                
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return None, f"Network error downloading image (attempt {attempt + 1}/{max_retries}): {str(e)}. Please check your internet connection."
            else:
                import time
                time.sleep(2 ** attempt)
                continue
        except Exception as e:
            if attempt == max_retries - 1:
                return None, f"Error saving image (attempt {attempt + 1}/{max_retries}): {str(e)}"
            else:
                import time
                time.sleep(1)
                continue

# Step 6: Gradio Web App
with gr.Blocks(theme=gr.themes.Default()) as demo:
    gr.Markdown("# 👗 AI Clothing Try-On (Gemini 2.5 Flash Image)")
    gr.Markdown(
        """Upload a photo of yourself and up to 4 clothing 
        items to see yourself wearing them using AI image generation."""
    )
    gr.Markdown(
        """
        **Environment Setup:**
        
        - API keys are now loaded from your environment variables (`OPENAI_API_KEY` and `GOOGLE_AI_API_KEY`).
        - To use this app, set these variables in your `.env` file or shell before launching.
        - No API key entry is required in the UI.
        - Uses **GPT-4o** for image classification and **Gemini 2.5 Flash Image** for try-on generation.
        """
    )

    gr.Markdown("## 👤 Upload Images")
    with gr.Row():
        person_img = gr.Image(label="Your Photo", type="filepath", height=400)
        clothing_files = gr.Files(
            label="Clothing Items (max 4)",
            file_types=["image"],
            file_count="multiple",
            type="filepath"
        )

    cloth_preview = gr.Gallery(
        label="Clothing Preview",
        columns=4,
        rows=1,
        interactive=False
    )
    clothing_files.change(
        fn=lambda paths: paths or [],
        inputs=[clothing_files],
        outputs=[cloth_preview],
        queue=False
    )

    gr.Markdown("## ⚙️ Generate Composite")
    gen_btn = gr.Button("Generate")
    result_img = gr.Image(label="Result", type="filepath", height=400)
    err_msg = gr.Textbox(label="Error", interactive=False)

    gen_btn.click(fn=generate_composite, inputs=[
                  person_img, clothing_files], outputs=[result_img, err_msg])

if __name__ == "__main__":
    demo.launch()
