FROM python:3.9-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
    git patch build-essential ripgrep ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ADD https://codeload.github.com/cai-jianfeng/compact-bench/tar.gz/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5 /tmp/compactbench.tar.gz
RUN mkdir /bench && tar -xzf /tmp/compactbench.tar.gz --strip-components=1 -C /bench \
    && rm /tmp/compactbench.tar.gz
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1
COPY pilot.py /pilot.py
WORKDIR /bench
