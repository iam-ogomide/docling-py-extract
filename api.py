from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import shutil
import os
import asyncio
from pathlib import Path
from datetime import datetime
import logging

# Import the DocETL pipeline
from docetl import DocETLPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="DocETL API",
    description="Document ETL Pipeline API for Bank Statement Processing",
    version="1.0.0"
)

# CORS middleware - allows frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline = None

# ============================================================================
# STARTUP & SHUTDOWN


@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup"""
    global pipeline
    logger.info("Starting DocETL API Server...")
    
    try:
        pipeline = DocETLPipeline(
            nats_url=os.getenv("NATS_URL", "nats://localhost:4222"),
            datalake_path=os.getenv("DATALAKE_PATH", "./datalake"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "50"))
        )
        logger.info("✓ Pipeline initialized successfully")
        
        # Ensure directories exist
        Path("./uploads").mkdir(exist_ok=True)
        Path("./datalake/raw").mkdir(parents=True, exist_ok=True)
        Path("./datalake/transformed").mkdir(parents=True, exist_ok=True)
        
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down DocETL API Server...")

# ============================================================================
# REQUEST/RESPONSE MODELS

class ProcessResponse(BaseModel):
    status: str
    document_id: str
    message: str
    transactions_count: int
    chunks_processed: int
    nats_sequence: int
    storage: Dict[str, str]
    processing_time_seconds: float

class HealthResponse(BaseModel):
    status: str
    service: str
    timestamp: str
    pipeline_ready: bool

class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str

# ============================================================================
# ENDPOINTS


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint - API information"""
    return {
        "service": "DocETL API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service="DocETL API",
        timestamp=datetime.now().isoformat(),
        pipeline_ready=pipeline is not None
    )

@app.post("/process", response_model=ProcessResponse)
async def process_document(file: UploadFile = File(...)):
    """
    Process a bank statement document through the ETL pipeline
    
    Args:
        file: PDF or JSON bank statement file
        
    Returns:
        ProcessResponse with processing results
    """
    start_time = datetime.now()
    
    # Validate file type
    if not file.filename.endswith(('.pdf', '.json')):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and JSON files are supported"
        )
    
    # Validate pipeline is ready
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized. Please try again later."
        )
    
    temp_file_path = None
    
    try:
        logger.info(f"Received file: {file.filename}")
        
        # Save uploaded file temporarily
        temp_file_path = f"./uploads/{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Saved temporary file: {temp_file_path}")
        
        # Process through pipeline
        logger.info("Starting ETL pipeline processing...")
        result = await pipeline.process_document(temp_file_path)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"✓ Processing complete: {result['document_id']}")
        
        return ProcessResponse(
            status="success",
            document_id=result["document_id"],
            message=f"Successfully processed {file.filename}",
            transactions_count=result["transactions_count"],
            chunks_processed=result["chunks_processed"],
            nats_sequence=result["nats_sequence"],
            storage=result["storage"],
            processing_time_seconds=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )
        
    finally:
        # Cleanup temporary file
        if temp_file_path and Path(temp_file_path).exists():
            try:
                Path(temp_file_path).unlink()
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temp file: {e}")

@app.get("/document/{document_id}")
async def get_document(document_id: str):
    """
    Retrieve processed document by ID
    
    Args:
        document_id: Document ID from processing
        
    Returns:
        Transformed CIM data
    """
    try:
        file_path = Path(f"./datalake/transformed/{document_id}.json")
        
        if not file_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Document not found: {document_id}"
            )
        
        return FileResponse(
            file_path,
            media_type="application/json",
            filename=f"{document_id}.json"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve document: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve document: {str(e)}"
        )

@app.get("/documents/list")
async def list_documents():
    """
    List all processed documents
    
    Returns:
        List of document IDs with metadata
    """
    try:
        transformed_path = Path("./datalake/transformed")
        
        if not transformed_path.exists():
            return {"documents": []}
        
        documents = []
        for file_path in transformed_path.glob("*.json"):
            stat = file_path.stat()
            documents.append({
                "document_id": file_path.stem,
                "filename": file_path.name,
                "size_bytes": stat.st_size,
                "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat()
            })
        
        # Sort by creation time (newest first)
        documents.sort(key=lambda x: x["created_at"], reverse=True)
        
        return {
            "total": len(documents),
            "documents": documents
        }
        
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {str(e)}"
        )

@app.delete("/document/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a processed document
    
    Args:
        document_id: Document ID to delete
        
    Returns:
        Success message
    """
    try:
        # Delete from both raw and transformed
        raw_files = list(Path("./datalake/raw").glob(f"{document_id}_*"))
        transformed_file = Path(f"./datalake/transformed/{document_id}.json")
        
        deleted = []
        
        for file_path in raw_files:
            file_path.unlink()
            deleted.append(str(file_path))
        
        if transformed_file.exists():
            transformed_file.unlink()
            deleted.append(str(transformed_file))
        
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Document not found: {document_id}"
            )
        
        logger.info(f"Deleted document: {document_id}")
        
        return {
            "status": "success",
            "message": f"Deleted document: {document_id}",
            "files_deleted": deleted
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {str(e)}"
        )

@app.get("/stats")
async def get_statistics():
    """
    Get pipeline statistics
    
    Returns:
        Statistics about processed documents
    """
    try:
        transformed_path = Path("./datalake/transformed")
        raw_path = Path("./datalake/raw")
        
        if not transformed_path.exists():
            return {
                "total_documents": 0,
                "total_raw_size_mb": 0,
                "total_transformed_size_mb": 0
            }
        
        transformed_files = list(transformed_path.glob("*.json"))
        raw_files = list(raw_path.glob("*"))
        
        total_transformed_size = sum(f.stat().st_size for f in transformed_files)
        total_raw_size = sum(f.stat().st_size for f in raw_files)
        
        return {
            "total_documents": len(transformed_files),
            "total_raw_files": len(raw_files),
            "total_raw_size_mb": round(total_raw_size / (1024 * 1024), 2),
            "total_transformed_size_mb": round(total_transformed_size / (1024 * 1024), 2),
            "storage_path": str(transformed_path.absolute())
        }
        
    except Exception as e:
        logger.error(f"Failed to get statistics: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get statistics: {str(e)}"
        )

# ============================================================================
# ERROR HANDLERS

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=str(exc),
            timestamp=datetime.now().isoformat()
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=datetime.now().isoformat()
        ).dict()
    )

# ============================================================================
# MAIN


if __name__ == "__main__":
    import uvicorn
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    # Run server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )