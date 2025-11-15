from typing import List, Dict, Any
from fastapi import FastAPI, Form, UploadFile, File, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pandas as pd
from io import StringIO
from datetime import datetime
import threading
import uuid

from auto_finance.config.di import create_container
from auto_finance.actions.analyze_stock import analyze_stocks
from auto_finance.agents.types import Portfolio


app = FastAPI(title="AutoFinance Web")
templates = Jinja2Templates(directory="auto_finance/webapp/templates")
jobs: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
def startup_event():
    # Initialize DI container once for the app
    app.state.container = create_container()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze-stock", response_class=HTMLResponse)
def analyze_stock_form(request: Request, stock_ticker: str = Form(...)):
    tickers: List[str] = [t.strip().upper() for t in stock_ticker.split(",") if t.strip()]
    results = analyze_stocks(tickers, app.state.container)
    return templates.TemplateResponse(
        "stock_results.html",
        {
            "request": request,
            "tickers": tickers,
            "results": results,
            "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        },
    )


@app.post("/analyze-stock.csv", response_class=PlainTextResponse)
def analyze_stock_csv(stock_ticker: str = Form(...)):
    # Generate a simple CSV from the analyze_stocks output
    tickers: List[str] = [t.strip().upper() for t in stock_ticker.split(",") if t.strip()]
    results = analyze_stocks(tickers, app.state.container)

    # Build CSV rows
    headers = [
        "Ticker",
        "Recommendation",
        "Confidence",
        "ShortTerm",
        "MediumTerm",
        "LongTerm",
        "TechnicalTrend",
        "FundamentalRating",
        "NewsSentiment",
        "Summary",
    ]
    lines = [",".join(headers)]
    for result in results:
        if result.success and result.data:
            data = result.data
            line = [
                result.ticker or "",
                str(data.get("recommendation", "")),
                str(data.get("confidence_level", "")),
                str(data.get("price_targets", {}).get("short_term", "")),
                str(data.get("price_targets", {}).get("medium_term", "")),
                str(data.get("price_targets", {}).get("long_term", "")),
                str(data.get("technical_analysis", {}).get("trend", "")),
                str(data.get("fundamental_analysis", {}).get("valuation", "")),
                str(data.get("news_analysis", {}).get("overall_sentiment", "")),
                '"' + str(data.get("summary", "")).replace('"', "'") + '"',
            ]
        else:
            line = [result.ticker or "", "ERROR", "", "", "", "", "", "", "", '"' + (result.error or "") + '"']
        lines.append(",".join(line))

    csv_text = "\n".join(lines)
    return PlainTextResponse(content=csv_text, media_type="text/csv")


@app.post("/manage-portfolio", response_class=HTMLResponse)
async def manage_portfolio(request: Request, file: UploadFile = File(...)):
    # Read uploaded CSV file into DataFrame
    content = await file.read()
    df = pd.read_csv(StringIO(content.decode("utf-8")))

    # Create background job
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "total": 1,
        "message": "Queued",
        "result": None,
        "error": None,
    }

    def progress_callback(done: int, total: int, message: str):
        jobs[job_id]["status"] = "running"
        jobs[job_id]["progress"] = done
        jobs[job_id]["total"] = total
        jobs[job_id]["message"] = message

    def worker():
        try:
            container = app.state.container
            portfolio_agent = container.portfolio_agent()
            portfolio = Portfolio.from_dataframe(df)
            result = portfolio_agent.run(portfolio=portfolio, progress_callback=progress_callback)
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["result"] = result
            jobs[job_id]["message"] = "Completed"
            jobs[job_id]["progress"] = jobs[job_id].get("total", 1)
        except Exception as e:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = str(e)
            jobs[job_id]["message"] = "Failed"

    threading.Thread(target=worker, daemon=True).start()

    return templates.TemplateResponse(
        "progress.html",
        {"request": request, "job_id": job_id},
    )


@app.get("/job-status/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "invalid job id"}, status_code=404)
    return JSONResponse({
        "status": job["status"],
        "progress": job.get("progress", 0),
        "total": job.get("total", 1),
        "message": job.get("message", ""),
    })


@app.get("/job-result/{job_id}", response_class=HTMLResponse)
def job_result(request: Request, job_id: str):
    job = jobs.get(job_id)
    if not job:
        return HTMLResponse("Invalid job id", status_code=404)
    if job["status"] != "completed":
        return HTMLResponse("Job not completed", status_code=400)
    result = job["result"]
    return templates.TemplateResponse(
        "portfolio_results.html",
        {
            "request": request,
            "success": result.success,
            "message": result.message,
            "error": result.error,
            "data": result.data or {},
            "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        },
    )


def run():
    import uvicorn

    uvicorn.run("auto_finance.webapp.app:app", host="127.0.0.1", port=8000, reload=False)


