#!/usr/bin/env bash
# Run only inside an existing allocation. No scheduler submissions or downloads.
set -euo pipefail
umask 077
R=${1:?Usage: bash research_track/checkpoints/suite.sh NEW_RESULTS_DIR PINNED_JPP_SOURCE [JPP_EVAL_DIR]}
authors=${2:?Supply the root of the pinned J++ source tree}
evals=${3:-"$authors/data/jlens/evaluations"}
py=${PYTHON:-.venv/bin/python}
test -d "$authors/src" && test -f research_track/checkpoints/snapshots.json || {
    echo 'Start in the ARENA root with the pinned J++ source available.' >&2
    exit 2
}
test -d "$evals" || {
    echo 'Supply the directory containing the six J++ evaluation files as the third argument.' >&2
    exit 2
}
command -v uv >/dev/null && command -v "$py" >/dev/null || {
    echo 'Put uv on PATH and point PYTHON at the model environment interpreter.' >&2
    exit 2
}
test -n "${CUDA_VISIBLE_DEVICES:-}" || {
    echo 'Choose the allocated device or four devices explicitly via CUDA_VISIBLE_DEVICES.' >&2
    exit 2
}
IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
case "${#devices[@]}" in
    1|4) ;;
    *) echo 'Expected one or four GPUs.' >&2; exit 2 ;;
esac
mkdir "$R"
printf '%s\n' j9 j27 single multi latent red > "$R/expected"
touch "$R/status"
# Transformers may otherwise resolve optional Hub kernels even for local snapshots.
export USE_HUB_KERNELS=0
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
# Seal the computation before replay. A successful process is insufficient
# if any of its reference inputs or saved scores differ from the protocol.
finish() {
    local computation=$? verification=0
    trap - EXIT
    echo "EXIT $computation $(date -u)" >> "$R/events"
    CUDA_VISIBLE_DEVICES="" "$py" -m research_track.checkpoints.audit "$R" \
        > "$R/audit.json" 2> "$R/audit.log" || verification=$?
    printf 'Computation exit %s, evidence audit exit %s\n' "$computation" "$verification"
    if ((computation)); then exit "$computation"; fi
    exit "$verification"
}
trap finish EXIT
trap 'echo "INTERRUPTED $(date -u)" >> "$R/events"; exit 143' TERM
cp "$0" "$R/job.sh"
uv pip freeze --python "$py" > "$R/environment.txt"
sha256sum research_track/checkpoints/*.py research_track/checkpoints/snapshots.json research_track/vision/*.py > "$R/src.sha256"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
"$py" - "${#devices[@]}" <<'CHECK'
import sys
import torch

count = int(sys.argv[1])
if torch.cuda.device_count() != count:
    raise RuntimeError("The chosen GPUs are not all visible.")
for index in range(count):
    with torch.cuda.device(index):
        if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_properties(index).total_memory < 60 * 2**30:
            raise RuntimeError("Use 80 GB BF16 GPUs for the full suite.")
        torch.cuda.synchronize(index)
        torch.cuda.reset_peak_memory_stats(index)
CHECK
declare -A snapshot
"$py" -m research_track.checkpoints.stage jpp jpp27 single-site multilayer latentlens > "$R/verified"
sed -n 's/^Verified //p' "$R/verified" > "$R/paths"
while read -r name folder; do snapshot[$name]=$folder;done < "$R/paths"
[[ "${#snapshot[@]}" == 11 ]]
failed=0
trial() {
    local name="$1" module="$2" start=$SECONDS
    shift 2
    echo "START $name $(date -u)" | tee -a "$R/events"
    if "$py" -u -m "research_track.checkpoints.$module" "$@" >"$R/$name.stdout" 2>"$R/$name.log"; then
        echo "$name OK $((SECONDS-start))s" | tee -a "$R/status"
    else
        local rc=$?
        echo "$name FAILED $rc $((SECONDS-start))s" | tee -a "$R/status"
        tail -8 "$R/$name.log" | cut -c1-160
        failed=1
    fi
}
jargs=(--device cuda:0 --upstream-source "$authors" --eval-dir "$evals" --cpu-threads 4)
lane() (
    export CUDA_VISIBLE_DEVICES="$1"
    shift
    for exp in "$@"; do
        case "$exp" in
            j9) trial j9 jpp --lens "${snapshot[map9]}/qwen3.5-9b/lens.pt" --model-dir "${snapshot[j9]}" "${jargs[@]}" --out "$R/j9.json" ;;
            j27) trial j27 jpp --model 27b --lens "${snapshot[map27]}/qwen3.6-27b/lens.pt" --model-dir "${snapshot[j27]}" "${jargs[@]}" --out "$R/j27.json" ;;
            single) trial single single_site run --device cuda:0 --out "$R/single-site" ;;
            multi) trial multi multilayer "${snapshot[multi-base]}" "${snapshot[multi-actor]}" --device cuda:0 --samples 4 ;;
            latent) trial latent latentlens "${snapshot[bank]}" --split test --out "$R/latent.json" ;;
            red) trial red red_worlds --run "$R/red-worlds" --batch-size 9 ;;
            *) exit 2 ;;
        esac
    done
    exit "$failed"
)
rc=0
if [[ "${#devices[@]}" == 1 ]]; then
    lane "${devices[0]}" j9 j27 single multi latent red || rc=1
else
    lane "${devices[0]}" j9 multi &
    first=$!
    lane "${devices[1]}" j27 &
    second=$!
    lane "${devices[2]}" single latent &
    third=$!
    lane "${devices[3]}" red &
    fourth=$!
    for task in "$first" "$second" "$third" "$fourth"; do
        wait "$task" || rc=1
    done
fi
cat "$R/status"
while read -r task; do
    grep -q "^$task OK " "$R/status" || rc=1
done < "$R/expected"
exit "$rc"
