FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Some networks (seen on an Azure VM) drop the large first TLS message that OpenSSL 3.5 sends by
# default (it offers a post-quantum key exchange), so HTTPS downloads time out, pip included.
# Offer only the classic key exchanges, which every server supports.
RUN printf 'openssl_conf = mars\n[mars]\nssl_conf = mars_ssl\n[mars_ssl]\nsystem_default = mars_tls\n[mars_tls]\nGroups = X25519:P-256:P-384\n' > /etc/ssl/mars-tls.cnf
ENV OPENSSL_CONF=/etc/ssl/mars-tls.cnf

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir -e ".[dev]"

COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
