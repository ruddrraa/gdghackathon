import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from routers import open_access, private_mode
from core import llm
from schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    status = llm.check_health()
    if status["ollama"] == "unreachable":
        print("FATAL: Ollama is not running.")
        print("Start it with: ollama serve")
    elif not status["model_available"]:
        print(f"WARNING: Model '{status['model']}' not found.")
        print(f"Pull it with: ollama pull {status['model']}")
        print(f"Available models: {status.get('available_models', [])}")
    else:
        print(f"Ollama ready - model: {status['model']}")
    yield


app = FastAPI(title="Clean Room RAG Backend", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(ValidationError)
async def validation_error_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=422,
        content={"code": "VALIDATION_ERROR", "message": str(exc.errors()[0]["msg"]), "retryable": False},
    )


app.include_router(open_access.router, prefix="/query")
app.include_router(private_mode.router, prefix="/private")


@app.get("/health", response_model=HealthResponse)
async def health():
    status = llm.check_health()
    return HealthResponse(
        ok=status["ollama"] == "ok" and status["model_available"],
        ollama=status["ollama"],
        model=status["model"],
        model_available=status["model_available"],
    )
