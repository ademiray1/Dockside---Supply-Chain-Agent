# One image, two roles: ROLE=worker (simulated engine) or ROLE=router (gateway).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROLE=worker
WORKDIR /app
COPY pyproject.toml README.md ./
COPY dockside ./dockside
RUN pip install --no-cache-dir . && useradd -u 10001 app
USER 10001
EXPOSE 8000 8080
CMD ["sh", "-c", "python -m dockside.sim.${ROLE}"]
