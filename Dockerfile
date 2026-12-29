# mercurio21 fork: official LiteLLM image + our patched source files on top.
# The admin UI is the exception: it is a static Next.js export, so it is built
# from the UI sources in this tree (stage ui-builder) and replaces the one in the
# base image. UI changes therefore reach the image without a COPY line below.
# This branch is based on the upstream release tag below; the patched
# files are taken from the same tag, so they match the installed package.
# Only files listed in COPY below reach the image: a change elsewhere in the
# tree (e.g. another litellm/ source file) is NOT deployed until it is added here.
# No patch logic lives here — all behaviour changes are commits in the tree.
# To upgrade: rebase the fork on the new tag, bump LITELLM_TAG + digest below.
ARG LITELLM_TAG=v1.115.1
# Same Node as litellm/ui/litellm-dashboard/.nvmrc (package.json requires >=24.14.1).
ARG UI_BUILD_IMAGE=node:24.19-alpine

FROM ${UI_BUILD_IMAGE} AS ui-builder
ENV NEXT_TELEMETRY_DISABLED=1 npm_config_fund=false npm_config_audit=false
WORKDIR /ui
COPY litellm/ui/litellm-dashboard/package.json litellm/ui/litellm-dashboard/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --prefer-offline
COPY litellm/ui/litellm-dashboard/ ./
RUN npm run build

FROM ghcr.io/berriai/litellm:${LITELLM_TAG}

USER root

ARG SP=/app/.venv/lib/python3.13/site-packages
COPY litellm/proxy/proxy_server.py ${SP}/litellm/proxy/proxy_server.py
COPY litellm/proxy/auth/login_utils.py ${SP}/litellm/proxy/auth/login_utils.py
COPY litellm/llms/gigachat/chat/transformation.py ${SP}/litellm/llms/gigachat/chat/transformation.py
COPY litellm/llms/openrouter/text_to_speech/transformation.py ${SP}/litellm/llms/openrouter/text_to_speech/transformation.py
COPY litellm/proxy/auth/litellm_license.py ${SP}/litellm/proxy/auth/litellm_license.py
COPY litellm/proxy/management_endpoints/mcp_management_endpoints.py ${SP}/litellm/proxy/management_endpoints/mcp_management_endpoints.py
COPY litellm/cost/shared/deployment_margin.py ${SP}/litellm/cost/shared/deployment_margin.py
COPY litellm/litellm_core_utils/litellm_logging.py ${SP}/litellm/litellm_core_utils/litellm_logging.py
COPY litellm/types/router.py ${SP}/litellm/types/router.py
COPY litellm/proxy/management_endpoints/cost_tracking_settings.py ${SP}/litellm/proxy/management_endpoints/cost_tracking_settings.py
COPY litellm/proxy/control_plane/proxy/dataplane_routes.json ${SP}/litellm/proxy/control_plane/proxy/dataplane_routes.json
COPY litellm/proxy/management_endpoints/model_management_endpoints.py ${SP}/litellm/proxy/management_endpoints/model_management_endpoints.py
COPY litellm/models/mcp_server.py ${SP}/litellm/models/mcp_server.py
COPY litellm/proxy/mcp_server/discoverable_endpoints.py ${SP}/litellm/proxy/mcp_server/discoverable_endpoints.py
COPY litellm/proxy/mcp_server/connect_ticket.py ${SP}/litellm/proxy/mcp_server/connect_ticket.py
COPY litellm/proxy/mcp_server/byok_oauth_endpoints.py ${SP}/litellm/proxy/mcp_server/byok_oauth_endpoints.py
COPY litellm/proxy/mcp_server/operations.py ${SP}/litellm/proxy/mcp_server/operations.py
COPY litellm/proxy/mcp_server/interactions.py ${SP}/litellm/proxy/mcp_server/interactions.py
COPY litellm/proxy/mcp_server/legacy_callbacks.py ${SP}/litellm/proxy/mcp_server/legacy_callbacks.py
COPY litellm/proxy/mcp_server/mcp_server_manager.py ${SP}/litellm/proxy/mcp_server/mcp_server_manager.py
COPY litellm/proxy/mcp_server/catalog.py ${SP}/litellm/proxy/mcp_server/catalog.py
COPY litellm/proxy/mcp_server/tool_search.py ${SP}/litellm/proxy/mcp_server/tool_search.py
COPY litellm/proxy/mcp_server/tool_snapshot.py ${SP}/litellm/proxy/mcp_server/tool_snapshot.py
COPY litellm/proxy/mcp_server/yandex_iam.py ${SP}/litellm/proxy/mcp_server/yandex_iam.py
COPY litellm/proxy/common_utils/semantic_text_index.py ${SP}/litellm/proxy/common_utils/semantic_text_index.py
COPY litellm/proxy/common_utils/pgvector_store.py ${SP}/litellm/proxy/common_utils/pgvector_store.py
COPY litellm/proxy-extras/litellm_proxy_extras/migrations/20261204000000_text_embedding_pgvector ${SP}/litellm_proxy_extras/migrations/20261204000000_text_embedding_pgvector
COPY litellm/proxy-extras/litellm_proxy_extras/text_embedding.prisma /tmp/text_embedding.prisma
RUN for f in ${SP}/litellm_proxy_extras/schema.prisma ${SP}/litellm/proxy/schema.prisma; do \
      grep -q LiteLLM_TextEmbedding "$f" || cat /tmp/text_embedding.prisma >> "$f"; \
    done && rm /tmp/text_embedding.prisma

# Admin UI. LITELLM_NON_ROOT=true makes the proxy serve /var/lib/litellm/ui, so
# that copy is the one that matters; the packaged one is the fallback.
# .litellm_ui_ready marks the runtime copy as already prepared.
COPY --from=ui-builder --chown=65532:0 /ui/out/ /var/lib/litellm/ui/
COPY --from=ui-builder /ui/out/ ${SP}/litellm/proxy/_experimental/out/
RUN touch /var/lib/litellm/ui/.litellm_ui_ready && chown 65532:0 /var/lib/litellm/ui/.litellm_ui_ready

COPY config.yaml /app/config.yaml
COPY claude_code.py /app/claude_code.py
COPY quota_tracker.py /app/quota_tracker.py
COPY dialogs_page.py /app/dialogs_page.py
COPY openrouter_video.py /app/openrouter_video.py

# Russian Ministry of Digital Development (Минцифры) root + sub CA: GigaChat
# (api.giga.chat, ngw.devices.sberbank.ru) chains to them and they are absent from
# standard trust stores. Appended to the system bundle (the base image's
# SSL_CERT_FILE, read by LiteLLM's HTTP clients) and to certifi (clients that
# ignore SSL_CERT_FILE), so no per-deployment ssl_verify is needed.
COPY certs/russian_trusted_root_ca.crt certs/russian_trusted_sub_ca.crt /tmp/ru-ca/
RUN for bundle in /etc/ssl/certs/ca-certificates.crt "$(python -c 'import certifi; print(certifi.where())')"; do \
      cat /tmp/ru-ca/*.crt >> "$bundle"; \
    done && rm -r /tmp/ru-ca \
    && python -c "import ssl; c = ssl.create_default_context(cafile='/etc/ssl/certs/ca-certificates.crt'); assert any('Russian Trusted Root CA' in str(x['subject']) for x in c.get_ca_certs())"

# Fail the build if the overlay does not import against the base image.
RUN python -c "import litellm.proxy.proxy_server, litellm.llms.gigachat.chat.transformation, litellm.llms.openrouter.text_to_speech.transformation, litellm.proxy.mcp_server.interactions, litellm.proxy.mcp_server.legacy_callbacks, claude_code, quota_tracker, dialogs_page, openrouter_video, litellm.proxy.auth.litellm_license as l; assert l.LicenseCheck().is_premium() is True"

USER 65532:0

# Entrypoint runs plain `litellm` unless given args; load our config explicitly.
CMD ["--config", "/app/config.yaml"]
