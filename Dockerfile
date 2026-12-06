FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY speechrec ./speechrec
RUN pip install --no-cache-dir ".[serve]"
COPY web ./web
COPY checkpoints ./checkpoints

ENV SPEECHREC_CHECKPOINT=checkpoints/conformer_mct.pt
EXPOSE 8000
CMD ["python", "-m", "speechrec.serve", "--host", "0.0.0.0", "--port", "8000"]
