#!/usr/bin/env bash
# Start the app on localhost. Machine-specific settings go in .env (gitignored, see .env.example).
# To reach it from other machines, e.g. on a tailnet:  tailscale serve --bg --http=80 8000
# and add the hostnames to NEG_HOSTS.
cd "$(dirname "$0")"
[ -f .env ] && . ./.env
exec "${NEG_PYTHON:-python}" -W ignore -m uvicorn server.app:app \
  --host 127.0.0.1 --port "${NEG_PORT:-8000}"
