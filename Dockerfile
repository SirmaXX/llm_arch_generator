FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY python_core/ python_core/
COPY web_ui/ web_ui/
COPY datasets/ datasets/

# Non-root kullanici (RCE riskini azaltir; yine de sandbox sart)
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 5000

CMD ["python3", "python_core/server.py"]
