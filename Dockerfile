# mercurio21 fork: official LiteLLM image + our patched source files on top.
# This branch is based on the upstream release tag below; the two patched
# files are taken from the same tag, so they match the installed package.
# No patch logic lives here — all behaviour changes are commits in the tree.
# To upgrade: rebase the fork on the new tag, bump LITELLM_TAG + digest below.
ARG LITELLM_TAG=v1.112.1
FROM ghcr.io/berriai/litellm:${LITELLM_TAG}@sha256:2a7674629d3fe9307c7906a2d72488de6a875e27228fbe0332756753ec4d24b2

USER root

ARG SP=/app/.venv/lib/python3.13/site-packages
COPY litellm/proxy/auth/litellm_license.py ${SP}/litellm/proxy/auth/litellm_license.py
COPY litellm/proxy/management_endpoints/model_management_endpoints.py ${SP}/litellm/proxy/management_endpoints/model_management_endpoints.py

COPY config.yaml /app/config.yaml
COPY anthropic_oauth_identity.py /app/anthropic_oauth_identity.py
COPY quota_tracker.py /app/quota_tracker.py

# Fail the build if the overlay does not import against the base image.
RUN python -c "import litellm.proxy.proxy_server, quota_tracker, litellm.proxy.auth.litellm_license as l; assert l.LicenseCheck().is_premium() is True"

USER 65532:0

# Entrypoint runs plain `litellm` unless given args; load our config explicitly.
CMD ["--config", "/app/config.yaml"]
