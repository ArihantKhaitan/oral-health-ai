FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user app.py ./
COPY --chown=user oral_ai ./oral_ai
COPY --chown=user web ./web
COPY --chown=user model ./model

USER user
ENV HOST=0.0.0.0 PORT=8501
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/health')"
CMD ["python", "app.py"]
