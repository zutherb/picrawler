FROM comfyui-rocm:identity
USER root
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build build-essential && rm -rf /var/lib/apt/lists/*
COPY piper1-gpl /piper
WORKDIR /piper
RUN python3 -m pip install --no-cache-dir -e ".[train]" && ./build_monotonic_align.sh && python3 setup.py build_ext --inplace
ENTRYPOINT []
