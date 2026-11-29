# Coding-subagent sandbox: Python 3.12 + uv, Node 22 + npm, pnpm and yarn 1, git.
#
#   docker build -t paf-coding:py312-node22 docker/coding-sandbox
#
# Use it from a coding leaf spec's `shell.executor` block with
# `image: paf-coding:py312-node22` and `setup_command: paf-prepare`
# (see docs/spec-reference.md#executor).
FROM node:22-slim AS node

FROM python:3.12-slim
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && ln -s ../lib/node_modules/corepack/dist/corepack.js /usr/local/bin/corepack \
    && apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g pnpm@10 yarn@1 \
    && npm cache clean --force \
    && pip install --no-cache-dir uv

# Commands run offline: skip calls that would only time out or nag.
ENV NEXT_TELEMETRY_DISABLED=1 \
    npm_config_update_notifier=false \
    npm_config_fund=false \
    npm_config_audit=false

COPY paf-prepare /usr/local/bin/paf-prepare
