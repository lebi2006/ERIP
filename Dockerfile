# ERIP - Enterprise Risk Intelligence Platform
# Docker Configuration

# Start with Python 3.10
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements first (for faster builds)
COPY requirements.txt .

# Install all packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Expose API port
EXPOSE 8000

# Start the API when container runs
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]