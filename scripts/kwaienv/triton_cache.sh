#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Triton / FLA 编译产物离线复用工具（搬运工：只打包/解包目录，不跑训练、不编译）
#
#   kernel 是「训练进程」的副产物：Triton 首次遇到某 kernel+shape 就地编译，
#   产物写入 TRITON_CACHE_DIR 指向的本地 /tmp 目录。本脚本只负责把那个目录在
#   「本地 /tmp」与「共享盘 /share」之间搬运。
#
#   restore : 共享盘 cache_part_*.tar.gz -> 本地 /tmp（训练直接命中、免编译）
#   pack    : 各节点本地 /tmp -> 共享盘 cache_part_<NNN>.tar.gz（一次性存盘）
#
# 所有路径/版本均由环境变量传入，与具体模型解耦（由 launcher 按 model/TP/CP/pad 派生）。
# =============================================================================

MODE="${1:-restore}"
HOST_FILE="${2:-}"

LOCAL_DIR="${TRITON_CACHE_LOCAL_DIR:-/tmp/triton_cache}"
SHARE_DIR="${TRITON_CACHE_SOURCE:-/share/triton_cache}"
PACK_DIR="${TRITON_CACHE_PACK_DIR:-${SHARE_DIR}}"
VERSION="${TRITON_CACHE_VERSION:-default}"
FORCE="${TRITON_CACHE_HYDRATE_FORCE:-0}"
SSH_USER="${TRITON_CACHE_SSH_USER:-root}"

SCRIPT_PATH="$(readlink -f "$0")"

usage() {
  cat <<EOF
Usage:
  $0 restore [hostfile]
  $0 pack [hostfile]

restore:
  Extract cache packages from ${SHARE_DIR} to ${LOCAL_DIR}.
  With a hostfile, run the same action on every host.

pack:
  Pack ${LOCAL_DIR} from every host into ${PACK_DIR}.
  Output names are cache_part_000.tar.gz, cache_part_001.tar.gz, ...

Environment:
  TRITON_CACHE_LOCAL_DIR=${LOCAL_DIR}   (must be under /tmp)
  TRITON_CACHE_SOURCE=${SHARE_DIR}
  TRITON_CACHE_PACK_DIR=${PACK_DIR}
  TRITON_CACHE_VERSION=${VERSION}
  TRITON_CACHE_HYDRATE_FORCE=1  re-extract even if the local marker matches

Examples:
  bash scripts/kwaienv/triton_cache.sh pack /etc/mpi/hostfile
  bash scripts/kwaienv/triton_cache.sh restore /etc/mpi/hostfile
  TRITON_CACHE_HYDRATE_FORCE=1 bash scripts/kwaienv/triton_cache.sh restore /etc/mpi/hostfile
EOF
}

log()  { echo "[triton-cache] $*"; }
die()  { echo "[triton-cache] Error: $*" >&2; exit 1; }

# 安全护栏：本地目录必须在 /tmp 下，防止误删其它目录
check_local_dir() {
  case "$LOCAL_DIR" in
    /tmp/*) ;;
    *) die "TRITON_CACHE_LOCAL_DIR must be under /tmp: ${LOCAL_DIR}" ;;
  esac
}

restore_local() {
  check_local_dir

  local marker="${LOCAL_DIR}/.triton_cache_version"
  if [ "$FORCE" != "1" ] &&
     [ -d "$LOCAL_DIR" ] &&
     [ -f "$marker" ] &&
     head -n 1 "$marker" | grep -qxF "$VERSION"; then
    log "cache ${VERSION} already exists, skip"
    return 0
  fi

  [ -d "$SHARE_DIR" ] || die "cache source not found: ${SHARE_DIR}"

  local tmp="${LOCAL_DIR}.restoring.$$"
  local old="${LOCAL_DIR}.previous.$$"
  local archives=()
  local archive
  rm -rf "$tmp" "$old"
  mkdir -p "$tmp"

  log "restore ${LOCAL_DIR} from ${SHARE_DIR}"

  mapfile -t archives < <(find "$SHARE_DIR" -maxdepth 1 -type f \( -name '*.tar.gz' -o -name '*.tgz' -o -name '*.tar' \) | sort)
  if [ "${#archives[@]}" -gt 0 ]; then
    for archive in "${archives[@]}"; do
      log "extract $(basename "$archive")"
      case "$archive" in
        *.tar.gz|*.tgz) tar -xzf "$archive" -C "$tmp" ;;
        *.tar) tar -xf "$archive" -C "$tmp" ;;
        *) die "unsupported archive: ${archive}" ;;
      esac
    done
  else
    tar -C "$SHARE_DIR" --exclude='./tmp.*' --exclude='tmp.*' -cf - . | tar -C "$tmp" -xf -
  fi

  printf "%s\nsource=%s\n" "$VERSION" "$SHARE_DIR" > "${tmp}/.triton_cache_version"

  if [ -e "$LOCAL_DIR" ]; then
    mv "$LOCAL_DIR" "$old"
  fi
  mv "$tmp" "$LOCAL_DIR"
  rm -rf "$old"

  log "restored ${LOCAL_DIR}"
}

pack_local() {
  check_local_dir
  [ -d "$LOCAL_DIR" ] || die "local cache is missing: ${LOCAL_DIR}"
  find "$LOCAL_DIR" -mindepth 1 -maxdepth 1 -print -quit | grep -q . || die "local cache is empty: ${LOCAL_DIR}"

  local name="${TRITON_CACHE_PACK_NAME:-cache_part_000}"
  local archive="${PACK_DIR}/${name}.tar.gz"
  local manifest="${PACK_DIR}/${name}.manifest.txt"
  local tmp="${archive}.tmp.$$"

  mkdir -p "$PACK_DIR"
  log "pack ${LOCAL_DIR} -> ${archive}"

  tar -C "$LOCAL_DIR" --exclude='./tmp.*' --exclude='tmp.*' -czf "$tmp" .
  mv "$tmp" "$archive"

  {
    echo "version=${VERSION}"
    echo "local_dir=${LOCAL_DIR}"
    echo "archive=${archive}"
    date -u +"created_utc=%Y-%m-%dT%H:%M:%SZ"
    tar -tzf "$archive" | wc -l | awk '{print "entries="$1}'
    sha256sum "$archive" 2>/dev/null || true
  } > "$manifest"

  log "packed ${archive}"
}

run_remote() {
  local host="$1"
  local remote_mode="$2"
  local pack_name="$3"

  ssh "${SSH_USER}@${host}" \
    "TRITON_CACHE_LOCAL_DIR=${LOCAL_DIR} \
     TRITON_CACHE_SOURCE=${SHARE_DIR} \
     TRITON_CACHE_PACK_DIR=${PACK_DIR} \
     TRITON_CACHE_PACK_NAME=${pack_name} \
     TRITON_CACHE_VERSION=${VERSION} \
     TRITON_CACHE_HYDRATE_FORCE=${FORCE} \
     bash ${SCRIPT_PATH} ${remote_mode}"
}

run_cluster() {
  local remote_mode="$1"
  local failed=0
  local index=0
  local host pack_name pid
  local pids=()

  if [ -z "$HOST_FILE" ] || [ ! -f "$HOST_FILE" ]; then
    log "no hostfile, run locally only"
    "$SCRIPT_PATH" "$remote_mode"
    return
  fi

  while read -r host; do
    [ -n "$host" ] || continue
    printf -v pack_name 'cache_part_%03d' "$index"
    run_remote "$host" "$remote_mode" "$pack_name" &
    pids+=("$!")
    index=$((index + 1))
  done < <(awk 'NF && $1 !~ /^#/ {print $1}' "$HOST_FILE" | awk 'NF && !seen[$0]++')

  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done

  return "$failed"
}

case "$MODE" in
  -h|--help|help) usage ;;
  restore|hydrate) run_cluster local-restore ;;
  pack) run_cluster local-pack ;;
  local-restore|local-hydrate) restore_local ;;
  local-pack) pack_local ;;
  *)
    usage >&2
    exit 2
    ;;
esac
