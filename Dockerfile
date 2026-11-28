# Serves the Part 3 model API (Flask + gunicorn-free dev server is enough for the capstone; swap in gunicorn for production)
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1
EXPOSE 5000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:5000/health')" || exit 1
CMD ["python", "-c", "import sys; sys.path.insert(0,'part3_machine_learning'); sys.path.insert(0,'part3_machine_learning/deployment'); import app; app.create_app().run(host='0.0.0.0', port=5000)"]
