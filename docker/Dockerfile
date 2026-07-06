# =============================================================================
# 生产 Dockerfile — 多阶段构建
# =============================================================================
# 使用示例:
#   docker build -t therapy-agent:latest -f docker/Dockerfile .
#   docker run -p 8000:8000 --env-file .env therapy-agent:latest
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: 构建阶段 — 安装编译工具链 + pip 依赖到 venv
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libgomp1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 创建虚拟环境（隔离于系统 Python）
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 先复制依赖文件，利用 Docker 层缓存
COPY requirements.txt .

# 安装 pip 依赖（GPU 用户可将 --index-url 替换为 pytorch 官方源）
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: 运行阶段 — 仅保留运行时依赖 + 非 root 用户
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime

# 运行时系统依赖（torch 需要 libgomp1，opencv 需要 GL 库，音频需要 ffmpeg）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制虚拟环境
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 创建非 root 用户
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# 复制应用代码（.dockerignore 已排除 .git / tests / docs / models 等）
COPY . .

# 复制入口脚本
COPY docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# 切换到非 root 用户
RUN chown -R appuser:appuser /app /opt/venv
USER appuser

EXPOSE 8000

# 健康检查 — 每 30s 探测 /ping（超时 5s），连续失败 3 次标记为 unhealthy
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s \
    CMD curl -f http://localhost:8000/ping || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["gunicorn", "-c", "gunicorn.conf.py", "api.main:app"]
