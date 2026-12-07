FROM python:3.12-slim
WORKDIR /app

# Some networks (seen on an Azure VM) drop the large first TLS message that OpenSSL 3.5 sends by
# default (it offers a post-quantum key exchange), so HTTPS downloads time out, pip included.
# Offer only the classic key exchanges, which every server supports.
RUN printf 'openssl_conf = mars\n[mars]\nssl_conf = mars_ssl\n[mars_ssl]\nsystem_default = mars_tls\n[mars_tls]\nGroups = X25519:P-256:P-384\n' > /etc/ssl/mars-tls.cnf
ENV OPENSSL_CONF=/etc/ssl/mars-tls.cnf

COPY pyproject.toml ./
COPY macro_agent ./macro_agent
COPY config ./config
RUN pip install --no-cache-dir ".[postgres]"
ENV MACRO_SCHEDULER=1
# the package is installed into site-packages, so point it at the config copied above
ENV MACRO_AGENT_CONFIG=/app/config/macro_agent.yaml
EXPOSE 8010
CMD ["macro-agent", "serve", "--port", "8010"]
