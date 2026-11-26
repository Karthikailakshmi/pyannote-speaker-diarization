"""FastAPI application: eight endpoints, background processing, CPU inference."""

from __future__ import annotations

import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import __version__
from .audio_converter import AudioError, FFmpegNotFoundError, probe_audio, safe_unlink
from .config import Settings, install_log_redaction, load_settings
from .formatting import format_duration
from .diarization import DiarizationEngine, run_job
from .jobs import Job, JobStatus, JobStore
from .reports import (
    attachment_headers, build_results, build_segments, render_csv, render_html, render_json, render_txt,
)
from .visualization_page import render_visualization_page

log = logging.getLogger("app")

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".webm"}
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
CHUNK_SIZE = 1024 * 1024
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def sanitize_filename(name: str | None) -> str:
    """Display-name sanitizer. Unicode is kept; path parts and Windows-illegal characters are not."""
    name = unicodedata.normalize("NFC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r'[\x00-\x1f\x7f<>:"|?*]', "_", name).strip(" .")
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    stem = stem[:100].strip(" .") or "audio"
    if stem.upper() in _RESERVED:
        stem = f"_{stem}"
    return stem + ext


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    settings = settings or load_settings()
    settings.ensure_dirs()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction(settings.hf_token)

    store = JobStore()
    engine = engine or DiarizationEngine(settings)
    # One worker => only one heavy inference at a time; extra jobs wait in "queued".
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diarize")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for stale in settings.temp_dir.glob("conv_*.wav"):  # leftovers from a crashed run
            safe_unlink(stale)
        if settings.model_config_error() is None:
            executor.submit(engine.warm_up)  # load the model in the background at startup
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="Speaker Diarization API (CPU)", version=__version__, lifespan=lifespan,
        description="Upload audio, run pyannote speaker diarization on CPU, and fetch results, "
                    "reports and visualizations. Job state is in memory and is lost on restart.",
    )
    app.state.settings, app.state.store, app.state.engine = settings, store, engine

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse({"detail": "Internal server error."}, status_code=500)

    # ------------------------------------------------------------ helpers
    def get_job(job_id: str) -> Job:
        job = store.get(job_id) if JOB_ID_RE.match(job_id) else None
        if job is None:
            raise HTTPException(404, "Job not found.")
        return job

    def get_completed_job(job_id: str) -> Job:
        job = get_job(job_id)
        if job.status == JobStatus.FAILED:
            raise HTTPException(422, {"message": "Processing failed.", "error": job.error})
        if job.status != JobStatus.COMPLETED:
            raise HTTPException(409, {"message": "Analysis is not finished yet.", "status": job.status.value})
        return job

    # ------------------------------------------------------------ 1. health
    @app.get("/health", tags=["system"])
    def health():
        problem = settings.model_config_error()
        return {"status": "ok", "version": __version__, "device": "cpu",
                "model_configured": problem is None, "model_config_issue": problem,
                "model_loaded": engine.is_loaded}

    # ------------------------------------------------------------ 2. upload
    @app.post("/upload", status_code=201, tags=["jobs"])
    async def upload(request: Request, file: UploadFile = File(...)):
        display_name = sanitize_filename(file.filename)
        ext = Path(display_name).suffix
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type '{ext or 'none'}'. "
                                     f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + 1024 * 1024:
            raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")

        job_id = store.new_id()
        path = settings.upload_dir / f"{job_id}{ext}"  # stored name never uses user input
        size = 0
        try:
            with open(path, "wb") as out:
                while chunk := await file.read(CHUNK_SIZE):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
                    await run_in_threadpool(out.write, chunk)
            if size == 0:
                raise HTTPException(400, "The uploaded file is empty.")
            try:
                info = await run_in_threadpool(probe_audio, path)
            except FFmpegNotFoundError as exc:
                raise HTTPException(503, str(exc)) from None
            except AudioError as exc:
                raise HTTPException(400, str(exc)) from None
        except BaseException:
            safe_unlink(path)
            raise
        finally:
            await file.close()

        store.add(Job(job_id, display_name, path, size, info))
        return {"job_id": job_id, "filename": display_name, "size_bytes": size,
                "total_audio_duration": format_duration(info.duration), "status": "uploaded",
                "analyze_url": f"/analyze/{job_id}"}

    # ------------------------------------------------------------ 3. analyze
    @app.post("/analyze/{job_id}", status_code=202, tags=["jobs"])
    def analyze(job_id: str):
        job = get_job(job_id)
        problem = settings.model_config_error()
        if problem:
            raise HTTPException(503, problem)
        if not job.stored_path.exists():
            raise HTTPException(410, "The uploaded file is no longer available. Upload it again.")
        started, current = store.begin_analysis(job_id)
        if not started:
            raise HTTPException(409, f"Job is already '{current.value}'.")
        executor.submit(run_job, job_id, store, settings, engine)
        return {"job_id": job_id, "status": "queued", "status_url": f"/status/{job_id}"}

    # ------------------------------------------------------------ 4. status
    @app.get("/status/{job_id}", tags=["jobs"])
    def status(job_id: str):
        job = get_job(job_id)
        body = {"job_id": job.job_id, "filename": job.original_filename, "status": job.status.value,
                "error": job.error, "created_at": job.created_at, "started_at": job.started_at,
                "finished_at": job.finished_at}
        if job.status == JobStatus.COMPLETED:
            body["results_url"] = f"/results/{job_id}"
        return body

    # ------------------------------------------------------------ 5. results
    @app.get("/results/{job_id}", tags=["results"])
    def results(job_id: str):
        return build_results(get_completed_job(job_id), settings)

    # ------------------------------------------------------------ 6. segments
    @app.get("/segments/{job_id}", tags=["results"])
    def segments(job_id: str):
        return build_segments(get_completed_job(job_id))

    # ------------------------------------------------------------ 7. report
    @app.get("/report/{job_id}", tags=["reports"], response_class=Response)
    def report(job_id: str,
               format: str = Query("html", pattern="^(html|txt|json|csv)$",
                                   description="html = preview (default); txt, json, csv = file download"),
               download: bool = Query(False, description="Force the HTML report to download as a file")):
        job = get_completed_job(job_id)
        if format == "html":
            headers = attachment_headers(job, "html") if download else {}
            return HTMLResponse(render_html(job, settings), headers=headers)
        renderers = {"txt": (render_txt, "text/plain"), "json": (render_json, "application/json"),
                     "csv": (render_csv, "text/csv")}
        render, media = renderers[format]
        return Response(render(job, settings), media_type=f"{media}; charset=utf-8",
                        headers=attachment_headers(job, format))

    # ------------------------------------------------------------ 8. visualizations
    @app.get("/visualizations/{job_id}", tags=["reports"], response_class=HTMLResponse)
    def visualizations(job_id: str):
        job = get_job(job_id)  # page itself polls /status, so unfinished jobs are fine
        return HTMLResponse(render_visualization_page(job.job_id))

    return app


app = create_app()
