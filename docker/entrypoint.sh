#!/bin/sh
# Révision des poids annoncée par l'API : celle notée au build (sauf si elle est déjà fixée).
if [ -z "$TAG_SUGGEST_MODEL_REVISION" ] && [ -r "$TAG_SUGGEST_ARTIFACTS_DIR/REVISION" ]; then
    TAG_SUGGEST_MODEL_REVISION="$(cat "$TAG_SUGGEST_ARTIFACTS_DIR/REVISION")"
    export TAG_SUGGEST_MODEL_REVISION
fi
# Dossiers temporaires de Nginx : créés ici, car un hébergeur (Render) peut monter un /tmp vide
# par-dessus celui de l'image.
mkdir -p /tmp/nginx
exec /opt/supervisor/bin/supervisord -c /etc/supervisord.conf
