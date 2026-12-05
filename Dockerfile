FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m app && mkdir -p instance app/uploads && chown -R app instance app/uploads
USER app
ENV APP_ENV=production PORT=7860
EXPOSE 7860
CMD gunicorn run:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT
