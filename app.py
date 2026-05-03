from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.server import router

app = FastAPI(
    title="Churn Prediction API",
    description="API to predict customer churn probability and risk level.",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the predictive routes
app.include_router(router)

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "model_version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    # This block allows running with `python app.py` as an alternative to `uvicorn app:app`
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
