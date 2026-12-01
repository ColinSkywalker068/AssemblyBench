FROM docker.io/library/python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 libgl1 libegl1 ffmpeg && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md constraints.txt /build/
COPY assemblybench /build/assemblybench/
RUN pip install --no-cache-dir -c /build/constraints.txt /build && rm -rf /build
COPY bundle /srv/bundle/
COPY robot-assets /opt/assemblybench-robot-assets/
COPY run.sh finalize.sh /srv/
ENV ASSEMBLYBENCH_ROBOT_ASSETS=/opt/assemblybench-robot-assets
WORKDIR /tmp
