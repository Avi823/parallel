import asyncio
import json
import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException,Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from blackboard import Blackboard, run_board
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
app = FastAPI()
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
boards: dict[str, Blackboard] = {}
tasks: set[asyncio.Task] = set()
class StartRequest(BaseModel):
    prompt: str
@app.get("/")
async def get_index():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/styles.css") #fallback route
async def get_styles():
    css_path = BASE_DIR / "styles.css"
    if not css_path.is_file():
        raise HTTPException(status_code = 404, detail = "styles.css not found")
    return FileResponse(css_path, media_type = "text/css")

@app.post("/start")
async def start_run(body: StartRequest):
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code = 400, detail= "Prompt is required")
    job_id = str(uuid.uuid4())
    board = Blackboard(user_request=prompt)
    boards[job_id] = board
    task = asyncio.create_task(run_board(board))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"job_id": job_id}
@app.get("/stream/{job_id}")
async def stream_board(job_id: str, request: Request):
    board = boards.get(job_id)
    if board is None:
        raise HTTPException(status_code = 404, detail = "Job not found")
    async def event_stream():
        while True:
            if await request.is_disconnected():
                break
            last_log_len = len(board.log)
            done = board.is_done()
            payload = {
                "status": board.status,
                "sections": board.sections,
                "log": board.log,
                "done": done,
            }
            yield f"data: {json.dumps(payload)}\n\n"
            if done:
                break
            await board.wait_for_update(last_log_len)
    return StreamingResponse(event_stream(), media_type="text/event-stream")