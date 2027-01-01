#!/bin/bash
# Run after provision.sh: restart ComfyUI only if the Impact Pack nodes are not loaded.
COMFY=/workspace/runpod-slim/ComfyUI
URL=http://127.0.0.1:8188

has_nodes() {
    for n in FaceDetailer BboxDetectorCombined_v2; do
        curl -s -m 10 "$URL/object_info/$n" | grep -q "\"$n\"" || return 1
    done
}
wait_up() {
    for _ in $(seq 60); do
        curl -s -m 10 -o /dev/null "$URL/system_stats" && return 0
        sleep 5
    done
    return 1
}

echo "--- Checking ComfyUI nodes ---"
wait_up || echo "ComfyUI is not responding, will start it"
if has_nodes; then echo "Nodes loaded, no restart needed"; exit 0; fi

pkill -f '^python main\.py'; sleep 5
cd "$COMFY" && source .venv-cu128/bin/activate || exit 1
setsid nohup python main.py --listen 0.0.0.0 --port 8188 --enable-cors-header \
    > /workspace/comfyui.log 2>&1 < /dev/null &

sleep 10
if wait_up && has_nodes; then
    echo "Restarted, nodes loaded"
else
    echo "Nodes still missing - check /workspace/comfyui.log"
fi
