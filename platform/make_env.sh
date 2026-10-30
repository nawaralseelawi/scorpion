#!/usr/bin/env bash
# Create platform/.env with fresh random secrets.
# Asks for the public host name and the Anthropic API key; the key is read without echo and is
# written only to .env (permissions 600). Refuses to overwrite an existing .env.
set -euo pipefail
cd "$(dirname "$0")"

if [ -e .env ]; then
  echo ".env already exists; remove it first if you really want new secrets." >&2
  exit 1
fi
command -v openssl >/dev/null || { echo "openssl is required" >&2; exit 1; }

read -r -p "Public host name (e.g. chat.example.org or 1-2-3-4.sslip.io): " domain
[ -n "$domain" ] || { echo "host name is required" >&2; exit 1; }
read -r -s -p "Anthropic API key (input hidden): " anthropic_key
echo
case "$anthropic_key" in
  sk-ant-*) ;;
  *) echo "that does not look like an Anthropic key (sk-ant-...)" >&2; exit 1 ;;
esac

umask 077
cat > .env <<ENV
SCORPION_DOMAIN=${domain}
ANTHROPIC_API_KEY=${anthropic_key}
LITELLM_MASTER_KEY=sk-$(openssl rand -hex 32)
SCORPION_SERVICE_KEY=$(openssl rand -hex 32)
SCORPION_LOG_HMAC_KEY=$(openssl rand -hex 32)
WEBUI_SECRET_KEY=$(openssl rand -hex 32)
SCORPION_LANG=ar
ENV
chmod 600 .env
echo ".env created (permissions 600). Secrets were not printed."
