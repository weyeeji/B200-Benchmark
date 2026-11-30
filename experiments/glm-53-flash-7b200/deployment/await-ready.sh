#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing serving shape}
seconds=${2:-900}
deadline=$((SECONDS + seconds))
case "$shape" in
    pp7|tp4|tp4-mtp) roles=(engine) ;;
    pd6-l1|pd6-l3|pd6-p4d2|pd7-l1) roles=(prefill decode router) ;;
    *) exit 2 ;;
esac

while (( SECONDS < deadline )); do
    if [[ "$shape" != pd[67]-* ]] || { curl -fs --connect-timeout 1 --max-time 3 http://127.0.0.1:32501/health >/dev/null &&
        curl -fs --connect-timeout 1 --max-time 3 http://127.0.0.1:32502/health >/dev/null; }; then
        if curl -fs --connect-timeout 1 --max-time 3 http://127.0.0.1:32500/v1/models | grep -q 'GLM-5.3-Flash'; then
            printf '%s GLM model endpoint ready (%s)\n' "$(date --iso-8601=seconds)" "$shape"
            exit 0
        fi
    fi
    for role in "${roles[@]}"; do
        container="cq-glm53-$shape-$role"
        if [[ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]]; then
            docker logs --timestamps --tail 60 "$container" >&2
            printf '%s exited before readiness\n' "$container" >&2
            exit 1
        fi
    done
    sleep 4
done
printf 'GLM model endpoint did not become ready within %ss (%s)\n' "$seconds" "$shape" >&2
exit 1
