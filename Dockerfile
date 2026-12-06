FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# The index is stored in /app/.chroma - mount a volume to keep it.
ENTRYPOINT ["python"]
CMD ["ask.py"]
