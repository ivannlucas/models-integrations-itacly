# One image per model: only that model's plugin is served and only its libraries, at the versions
# its AI team delivered, are installed (app/plugins/<plugin>/requirements.txt, an exact lock).
# Build with deployment/images/build.sh, which passes the three arguments below; by hand:
#   docker build --build-arg PLUGIN=ml25_wine_sulphites --build-arg MODEL_ID=ml25-wine-sulphites \
#     --build-arg PYTHON_VERSION=$(cat app/plugins/ml25_wine_sulphites/python-version) \
#     -t models-inference-svc/ml25-wine-sulphites:<tag> .
ARG PYTHON_VERSION=3.12.16
FROM python:${PYTHON_VERSION}-slim
LABEL maintainer="Luce Innovative Technologies"

ARG PLUGIN
ARG MODEL_ID

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT="8080"
ENV HOST="0.0.0.0"
ENV LOG_LEVEL=INFO
ENV TORCH_HOME=/app/.cache/torch
# librosa (ml41) JIT-compiles with numba cache=True; site-packages is root-owned and the
# luceit user has no home, so numba needs an explicit writable cache dir.
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
# The image serves exactly this model: main.py refuses to start with another MODEL.
ENV IMAGE_MODEL=${MODEL_ID}
ENV MODEL=${MODEL_ID}

WORKDIR /app
EXPOSE ${PORT}

# libgomp1 (OpenMP runtime) is installed on its own so autoremove keeps it: build-essential
# brings it in through gcc and removing build-essential would take it away. lightgbm (ml22)
# links it from the system; the other OpenMP users (torch, xgboost, scikit-learn) bundle theirs.
# post_install.sh is optional (ml5 builds detectron2 from a pinned commit after torch is in).
COPY app/plugins/${PLUGIN}/requirements.txt app/plugins/${PLUGIN}/post_install.s[h] /tmp/plugin/

RUN test -n "${PLUGIN}" && test -n "${MODEL_ID}" \
    && apt update && apt install -y --no-install-recommends build-essential git libgl1 libglib2.0-0 libgomp1 \
    && pip install --no-cache-dir -r /tmp/plugin/requirements.txt \
    && if [ -f /tmp/plugin/post_install.sh ]; then sh /tmp/plugin/post_install.sh; fi \
    && apt remove -y build-essential git \
    && apt autoremove -y \
    && rm -rf /var/lib/apt/lists/* /tmp/plugin \
    && groupadd -r luceit && adduser --system --no-create-home luceit \
    && chown -R luceit:luceit /app

COPY main.py ./
COPY app ./app
RUN chown -R luceit:luceit /app

USER luceit

CMD ["/bin/sh", "-c", "exec uvicorn --host ${HOST:-0.0.0.0} --port ${PORT:-8080} main:app"]
