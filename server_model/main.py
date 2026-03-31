import asyncio
import base64
import importlib
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytz
from fastapi import APIRouter, FastAPI, File, HTTPException, Request, UploadFile
from fastapi import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

try:
    from config import IMAGE_DIR, MODEL_DIR, MODEL_IMG_DIR, UPLOAD_DIR
except ModuleNotFoundError:
    from ..config import IMAGE_DIR, MODEL_DIR, MODEL_IMG_DIR, UPLOAD_DIR


STD_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = STD_DIR / "public"
APP_ROOT_PATH = os.getenv("APP_ROOT_PATH", "").rstrip("/")
timezone = pytz.timezone("Asia/Seoul")
router = APIRouter()
LATEST_MONITORING_PATH = Path(MODEL_DIR) / "result" / "latest_monitoring_snapshot.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    for directory in (PUBLIC_DIR, Path(UPLOAD_DIR), Path(IMAGE_DIR), Path(MODEL_IMG_DIR), Path(MODEL_DIR) / "result"):
        directory.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    lifespan=lifespan,
    root_path=APP_ROOT_PATH,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")
for asset_dir in ("css", "js", "img", "fontawesome"):
    asset_path = PUBLIC_DIR / asset_dir
    if asset_path.exists():
        app.mount(f"/{asset_dir}", StaticFiles(directory=str(asset_path)), name=asset_dir)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    ico = PUBLIC_DIR / "favicon.ico"
    if ico.exists():
        return FileResponse(str(ico), media_type="image/x-icon")
    return Response(status_code=204)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    response: Response
    try:
        response = await call_next(request)
    finally:
        pass
    return response


def _b64_png(path: Path) -> str:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_payload(forecast_path: Path, monitor_path: Path, metrics: dict, model_metadata: dict, monitoring: dict, saved_filename: str) -> dict:
    generated_at = datetime.now(timezone).isoformat()
    return {
        "forecast_plot": _b64_png(forecast_path),
        "monitor_plot": _b64_png(monitor_path),
        "metrics": metrics,
        "model_metadata": model_metadata,
        "monitoring": monitoring,
        "status": monitoring["status"],
        "message": monitoring["message"],
        "saved_filename": saved_filename,
        "evaluation_timestamp": generated_at,
        "realtime": {
            "enabled": True,
            "poll_interval_seconds": 15,
            "last_refreshed_at": generated_at,
        },
    }


def _save_latest_snapshot(payload: dict):
    LATEST_MONITORING_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATEST_MONITORING_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_latest_snapshot() -> dict:
    if not LATEST_MONITORING_PATH.exists():
        raise HTTPException(status_code=404, detail="No monitoring snapshot available yet.")
    return json.loads(LATEST_MONITORING_PATH.read_text(encoding="utf-8"))


async def _read_csv_async(file_path: Path) -> pd.DataFrame:
    def _read():
        return pd.read_csv(file_path)

    return await asyncio.to_thread(_read)


def _validate_upload_columns(dataset: pd.DataFrame):
    required_columns = {"date", "store", "item", "sales"}
    missing = required_columns.difference(dataset.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV must contain columns: {', '.join(sorted(required_columns))}",
        )


@app.get("/health")
def health():
    snapshot_exists = LATEST_MONITORING_PATH.exists()
    return {"status": "ok", "root_path": APP_ROOT_PATH or "/", "monitoring_snapshot": snapshot_exists}


@app.get("/")
def root():
    index_html = PUBLIC_DIR / "index.html"
    if not index_html.exists():
        return {"message": "public/index.html not found. Place your frontend under /public or use /static."}

    html = index_html.read_text(encoding="utf-8", errors="ignore")
    root_path = APP_ROOT_PATH or "/"
    if "<base" not in html.lower():
        html = html.replace("<head>", f'<head><base href="{root_path if root_path.endswith("/") else root_path + "/"}">', 1)
    return HTMLResponse(content=html)


@router.post("/upload")
async def post_data_set(file: UploadFile = File(...)):
    try:
        current_time = datetime.now(timezone).strftime("%Y%m%d_%H%M%S")
        new_filename = f"{current_time}_{file.filename}"
        file_location = Path(UPLOAD_DIR) / new_filename

        contents = await file.read()
        await asyncio.to_thread(file_location.write_bytes, contents)

        dataset = await _read_csv_async(file_location)
        _validate_upload_columns(dataset)

        model_mod = importlib.import_module(".model", package=__package__)
        monitor_mod = importlib.import_module(".weight_used_model", package=__package__)

        forecast_plot_path, metrics, prediction_frame, model_metadata = await asyncio.to_thread(model_mod.process, dataset, False)
        monitor_plot_path, monitoring = await asyncio.to_thread(
            monitor_mod.process_from_prediction_frame,
            prediction_frame,
            metrics,
            model_metadata,
        )

        if monitoring.get("retraining_required"):
            forecast_plot_path, metrics, prediction_frame, model_metadata = await asyncio.to_thread(model_mod.process, dataset, True)
            monitor_plot_path, monitoring = await asyncio.to_thread(
                monitor_mod.process_from_prediction_frame,
                prediction_frame,
                metrics,
                model_metadata,
            )

        forecast_path = Path(forecast_plot_path)
        monitor_path = Path(monitor_plot_path)
        payload = _build_payload(forecast_path, monitor_path, metrics, model_metadata, monitoring, new_filename)
        _save_latest_snapshot(payload)
        return payload

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/download")
async def download_forecast():
    try:
        monitor_mod = importlib.import_module(".weight_used_model", package=__package__)
        file_path = Path(monitor_mod.get_forecast_png())
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
        return FileResponse(path=str(file_path), media_type="application/octet-stream", filename="demand_forecast.png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/download_monitor")
async def download_monitor():
    try:
        monitor_mod = importlib.import_module(".weight_used_model", package=__package__)
        file_path = Path(monitor_mod.get_monitor_png())
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
        return FileResponse(path=str(file_path), media_type="application/octet-stream", filename="aiops_monitor.png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/monitoring/current")
async def current_monitoring_snapshot():
    return _load_latest_snapshot()


@router.get("/view-download")
async def view_downloaded_image():
    try:
        monitor_mod = importlib.import_module(".weight_used_model", package=__package__)
        forecast_path = Path(monitor_mod.get_forecast_png())
        monitor_path = Path(monitor_mod.get_monitor_png())
        forecast_img = _b64_png(forecast_path)
        monitor_img = _b64_png(monitor_path)
        return HTMLResponse(
            content=f"""
            <html>
                <body style="font-family: sans-serif; background: #0f172a; color: white; padding: 24px;">
                    <h1>Retail Demand Forecast AIOps</h1>
                    <h3>Forecast Plot</h3>
                    <img src="{forecast_img}" alt="Forecast Plot" style="max-width: 100%; margin-bottom: 24px;" />
                    <h3>Monitoring Plot</h3>
                    <img src="{monitor_img}" alt="Monitoring Plot" style="max-width: 100%;" />
                </body>
            </html>
            """
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


app.include_router(router)
