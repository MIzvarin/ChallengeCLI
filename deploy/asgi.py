"""Serve the bundled web client after API routes."""

from fastapi.staticfiles import StaticFiles

from fitagent.api import app

app.mount("/", StaticFiles(directory="static", html=True), name="web")
