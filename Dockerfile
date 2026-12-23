FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPTIONS_DATA_DIR=/app/data

WORKDIR /app

# Create non-root user for hardened execution
RUN useradd --create-home --shell /bin/bash trader

COPY pyproject.toml ./
COPY src ./src
COPY run_research.py run_round2_research.py options_paper_runner.py audit_paper_drift.py etf_paper_runner.py compare_ab_paper.py ./

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    mkdir -p /app/data/cache && \
    chown -R trader:trader /app

USER trader

VOLUME ["/app/data"]

ENTRYPOINT ["python", "options_paper_runner.py"]
CMD ["--daemon", "--interval-seconds", "900"]
