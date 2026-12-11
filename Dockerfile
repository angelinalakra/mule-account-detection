# Dockerfile for FraudGuard 360

FROM python:3.9-slim

WORKDIR /app

# System deps for sklearn
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Preprocess + train (assumes creditcard.csv is in data/)
RUN python -c "from backend.data_engineering.preprocessing import preprocess; preprocess()" && \
    python -c "from backend.models.train_models import train_all; train_all()"

EXPOSE 5000

CMD ["python", "app.py"]
