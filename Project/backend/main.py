"""
AeroVision Backend - FastAPI Application
Radar Object Classification with Jamming Detection
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List, Optional
import uvicorn
import os

from ml_pipeline import AeroVisionPipeline
from schemas import ClassificationResponse, HealthResponse

# Initialize FastAPI app
app = FastAPI(
    title="AeroVision API",
    description="CNN + Temporal Attention Network for Radar Object Classification",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ML Pipeline
ml_pipeline = AeroVisionPipeline()

# ===== API Endpoints =====

@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve the frontend index.html"""
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(frontend_path)


@app.get("/styles.css", response_class=FileResponse)
async def serve_css():
    """Serve the CSS file"""
    css_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "styles.css")
    return FileResponse(css_path, media_type="text/css")


@app.get("/app.js", response_class=FileResponse)
async def serve_js():
    """Serve the JavaScript file"""
    js_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.js")
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=ml_pipeline.is_model_loaded(),
        version="1.0.0"
    )


@app.post("/api/classify", response_model=ClassificationResponse)
async def classify(
    files: List[UploadFile] = File(...),
    data_type: str = Form(default="image")
):
    """
    Classify uploaded Range-Doppler images or radar data.
    
    Args:
        files: List of uploaded files (images or radar data)
        data_type: Type of data - 'image' or 'radar'
    
    Returns:
        ClassificationResponse with predicted class, confidence, and jamming status
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    # Validate data type
    if data_type not in ["image", "radar"]:
        raise HTTPException(status_code=400, detail="Invalid data_type. Must be 'image' or 'radar'")
    
    try:
        # Read file contents
        file_contents = []
        file_names = []
        
        for file in files:
            content = await file.read()
            file_contents.append(content)
            file_names.append(file.filename)
        
        # Run classification pipeline
        result = await ml_pipeline.classify(
            file_contents=file_contents,
            file_names=file_names,
            data_type=data_type
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.post("/api/batch-classify")
async def batch_classify(
    files: List[UploadFile] = File(...),
    data_type: str = Form(default="image")
):
    """
    Batch classification endpoint for multiple sequences.
    """
    results = []
    
    for file in files:
        content = await file.read()
        result = await ml_pipeline.classify(
            file_contents=[content],
            file_names=[file.filename],
            data_type=data_type
        )
        results.append({
            "filename": file.filename,
            "result": result
        })
    
    return {"batch_results": results}


@app.get("/api/classes")
async def get_classes():
    """Get available classification classes"""
    return {
        "classes": [
            {"id": 0, "name": "Drone", "description": "Small unmanned aerial vehicles"},
            {"id": 1, "name": "Bird", "description": "Flying birds"},
            {"id": 2, "name": "Aircraft", "description": "Larger manned aerial vehicles"},
            {"id": 3, "name": "Ground Vehicle", "description": "Ground-based vehicles"}
        ]
    }


@app.get("/api/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    return {
        "model_name": "AeroVision CNN-TAN",
        "architecture": "CNN + Temporal Attention Network",
        "input_format": "Range-Doppler Images (sequences)",
        "num_classes": 4,
        "features": {
            "classification": True,
            "jamming_detection": True,
            "attention_visualization": True
        },
        "supported_formats": {
            "image": ["png", "jpg", "jpeg", "bmp"],
            "radar": ["csv", "npy", "json"]
        }
    }


# Mount static files for frontend
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


# ===== Main Entry Point =====
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
