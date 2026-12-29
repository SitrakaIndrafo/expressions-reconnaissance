FROM python:3.12
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py page.html ./
COPY modele.pkl models/model.pkl
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}
