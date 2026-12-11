FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

ENV HOST=0.0.0.0
ENV PORT=5000
ENV FLASK_ENV=production
ENV FLASK_DEBUG=0
ENV CORS_ORIGINS=
ENV MAX_REQUEST_BYTES=16384

EXPOSE 5000
CMD ["waitress-serve", "--host=0.0.0.0", "--port=5000", "wsgi:application"]
