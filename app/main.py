"""
FastAPI application for Whisper STT using OpenAI's whisper (fallback).
Use this if faster-whisper installation fails on Jetson.

Note: This is slower than faster-whisper but more compatible.
"""

import io
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Optional

import psutil
import whisper
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUESTS_TOTAL = Counter('whisper_requests_total', 'Total transcription requests')
REQUESTS_FAILED = Counter('whisper_requests_failed', 'Failed transcription requests')
PROCESSING_TIME = Histogram('whisper_processing_seconds', 'Time spent processing audio')
GPU_MEMORY = Gauge('whisper_gpu_memory_mb', 'GPU memory usage in MB')
ACTIVE_REQUESTS = Gauge('whisper_active_requests', 'Number of active requests')

# Global variables
whisper_model = None

# Configuration
MODEL_SIZE = os.getenv("MODEL_SIZE", "small")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class TranscriptionResponse(BaseModel):
    """Response model for transcription."""
    text: str
    language: str
    processing_time: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    global whisper_model

    logger.info(f"Loading Whisper model: {MODEL_SIZE}")
    logger.info(f"Device: {DEVICE}")

    try:
        whisper_model = whisper.load_model(MODEL_SIZE, device=DEVICE)
        logger.info("Whisper model loaded successfully")

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

    yield

    logger.info("Application shutdown complete")


app = FastAPI(
    title="Whisper STT Service",
    description="Speech-to-Text service using OpenAI Whisper",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    """Health check endpoint for k8s liveness probe."""
    return {
        "status": "healthy",
        "model": MODEL_SIZE,
        "implementation": "openai-whisper"
    }


@app.get("/ready")
async def readiness_check():
    """Readiness check endpoint for k8s readiness probe."""
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "status": "ready",
        "model": MODEL_SIZE,
        "device": DEVICE
    }


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type="text/plain")


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None)
):
    """Transcribe audio file to text."""
    ACTIVE_REQUESTS.inc()

    try:
        audio_data = await audio.read()

        if len(audio_data) == 0:
            raise HTTPException(status_code=400, detail="Empty audio file")

        # Save audio to temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            f.write(audio_data)
            temp_path = f.name

        start_time = time.time()

        # Transcribe
        result = whisper_model.transcribe(
            temp_path,
            language=language,
            fp16=(DEVICE == "cuda")
        )

        # Clean up temp file
        os.unlink(temp_path)

        processing_time = time.time() - start_time

        # Update metrics
        REQUESTS_TOTAL.inc()
        PROCESSING_TIME.observe(processing_time)

        # Update GPU memory metric
        try:
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024
                GPU_MEMORY.set(gpu_memory)
        except Exception as e:
            logger.debug(f"Could not get GPU memory: {e}")

        return TranscriptionResponse(
            text=result['text'].strip(),
            language=result.get('language', 'unknown'),
            processing_time=processing_time
        )

    except HTTPException:
        REQUESTS_FAILED.inc()
        raise
    except Exception as e:
        logger.error(f"Error in transcribe endpoint: {e}")
        REQUESTS_FAILED.inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.get("/stats")
async def get_stats():
    """Get current service statistics."""
    try:
        gpu_memory = None
        if torch.cuda.is_available():
            gpu_memory = {
                "allocated_mb": torch.cuda.memory_allocated() / 1024 / 1024,
                "reserved_mb": torch.cuda.memory_reserved() / 1024 / 1024,
                "max_allocated_mb": torch.cuda.max_memory_allocated() / 1024 / 1024
            }
    except Exception:
        gpu_memory = None

    return {
        "model": MODEL_SIZE,
        "device": DEVICE,
        "gpu_memory": gpu_memory,
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "implementation": "openai-whisper"
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )
