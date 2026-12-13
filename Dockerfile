FROM python:3.13-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN mkdir -p auction_sim/build && chown 1000:1000 auction_sim/build

RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir "pybind11>=3,<4"

FROM base AS train
RUN python -m pip install --no-cache-dir "numpy>=2,<3" \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
COPY auction_sim/ auction_sim/
COPY auction_engine/ auction_engine/
COPY bot_training/ bot_training/
USER 1000:1000
RUN python -m unittest auction_engine.test_batch auction_engine.test_room auction_engine.test_evaluate \
    && python -m unittest discover -s auction_sim
ENTRYPOINT ["python", "bot_training/self_play.py"]

FROM base AS web
COPY auction_sim/ auction_sim/
COPY auction_engine/ auction_engine/
USER 1000:1000
EXPOSE 8765
CMD ["python", "auction_sim/server.py", "--host", "0.0.0.0", "--port", "8765"]
