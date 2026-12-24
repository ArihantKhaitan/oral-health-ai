"""Oral Health AI. Run `python app.py`, then open http://localhost:8501."""
import os

import uvicorn

if __name__ == '__main__':
    uvicorn.run('oral_ai.server:app', host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', 8501)))
