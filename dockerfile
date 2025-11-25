# Dockerfile

# 1. Base image: slim Python
FROM python:3.11-slim

# 2. Set working directory
WORKDIR /app

# 3. Install system dependencies (optional but useful for manylibs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy requirements and install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy application code, recipes, and local model into the image
# NOTE: This will make the image large because it includes qwen1.5b
COPY app ./app
COPY recipes ./recipes
COPY qwen1.5b ./qwen1.5b
COPY test_local.py ./test_local.py

# 6. Environment variables (optional)
ENV PYTHONUNBUFFERED=1

# 7. Expose FastAPI port
EXPOSE 8000

# 8. Default command: run the API with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
