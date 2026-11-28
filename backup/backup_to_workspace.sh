#!/usr/bin/env bash
# /root 의 프로젝트를 /workspace(GeeseFS 객체 저장소)로 백업한다. cron 없이 tmux 안에서 주기 실행.
#
# 사용법:
#   bash backup/backup_to_workspace.sh dry-run   # 무엇이 복사될지만 확인(아무것도 쓰지 않음)
#   bash backup/backup_to_workspace.sh once      # 한 번 백업
#   bash backup/backup_to_workspace.sh loop      # INTERVAL_HOURS 마다 반복
#
# 환경변수: DEST, INTERVAL_HOURS(기본 6), INCLUDE_BIG_CACHE=1(020 임베딩까지 포함. 016 임베딩은 기본 포함)
#
# 원본에서 지운 파일은 백업에서 지우지 않는다(--delete 미사용). 실수로 지운 파일을 되살릴 수 있게 하기 위함.
set -euo pipefail

SRC="/root/2026-finance-ai-project/"
DEST="${DEST:-/workspace/backup/2026-finance-ai-project/}"
INTERVAL_HOURS="${INTERVAL_HOURS:-6}"
INCLUDE_BIG_CACHE="${INCLUDE_BIG_CACHE:-0}"
LOG="/workspace/backup/backup.log"
LOCK="/tmp/backup_to_workspace.lock"

EXCLUDES=(
  --exclude='.venv/'          # uv로 다시 만들 수 있음(심볼릭 링크 포함)
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.tmp.npz'       # 쓰는 중인 임시 파일
)
# 016 전체 뉴스 임베딩(약 85GB)은 다시 만드는 비용이 커서 백업에 포함한다.
if [[ "$INCLUDE_BIG_CACHE" != "1" ]]; then
  EXCLUDES+=(
    --exclude='members/wooooooooook/020_news_stock_model/features/article_emb.npy' # 약 11GB, 016 캐시로 몇 분이면 재생성
  )
fi

# GeeseFS는 권한·소유자·원래 수정 시각을 보존하지 못할 수 있다.
#   --update : 대상이 원본보다 새로우면 건너뜀 → 매번 전체를 다시 올리지 않음
# --inplace는 쓰지 않는다: 전송이 끊기면 잘린 파일이 최종 이름으로 남고 수정 시각이 원본보다 새로워서,
# --update 때문에 다음 주기에도 건너뛰게 된다. 기본 방식(임시 파일에 쓴 뒤 이름 변경)은 완성된 파일만 남긴다.
# -t(수정 시각 유지)도 쓰지 않는다: GeeseFS가 시각 설정을 거부해("failed to set times: Operation not permitted")
# 파일마다 오류가 나고 rsync가 실패 코드로 끝난다. 시각을 유지하지 않으면 백업 파일의 시각이 업로드 시각이 되고,
# --update가 "대상이 더 새로움"으로 판단해 건너뛴다.
RSYNC_OPTS=(-r --update --no-perms --no-owner --no-group --stats --human-readable)

check_mount() {
  # 마운트가 풀린 상태에서 /workspace에 쓰면 컨테이너 로컬 디스크에 쌓이므로 중단
  if ! mountpoint -q /workspace; then
    echo "오류: /workspace 가 마운트되어 있지 않음. 백업 중단." >&2
    return 1
  fi
}

run_once() {
  check_mount || return 1
  mkdir -p "$DEST"
  echo "===== $(date '+%F %T') 백업 시작 -> $DEST (020 임베딩 포함: $INCLUDE_BIG_CACHE)"
  local rc=0
  rsync "${RSYNC_OPTS[@]}" "${EXCLUDES[@]}" "$SRC" "$DEST" || rc=$?
  # 24: 복사 중에 원본 파일이 사라짐(실험이 실행 중일 때 생길 수 있음). 다음 주기에 반영된다
  if [[ $rc -ne 0 && $rc -ne 24 ]]; then
    echo "===== $(date '+%F %T') 실패 (rsync 종료 코드 $rc)"
    return "$rc"
  fi
  echo "===== $(date '+%F %T') 완료 (rsync 종료 코드 $rc)"
}

case "${1:-}" in
  dry-run)
    check_mount
    rsync "${RSYNC_OPTS[@]}" "${EXCLUDES[@]}" --dry-run --itemize-changes "$SRC" "$DEST" | tail -n 40
    ;;
  once | loop)
    check_mount
    mkdir -p "$(dirname "$LOG")"
    exec 9>"$LOCK"
    flock -n 9 || { echo "이미 백업이 실행 중" >&2; exit 1; }   # 중복 실행 방지
    if [[ "$1" == "once" ]]; then
      run_once 2>&1 | tee -a "$LOG"
    else
      while true; do
        run_once 2>&1 | tee -a "$LOG" || echo "이번 주기 실패. 다음 주기에 다시 시도" | tee -a "$LOG"
        echo "다음 실행: ${INTERVAL_HOURS}시간 뒤"
        sleep "$((INTERVAL_HOURS * 3600))"
      done
    fi
    ;;
  *)
    echo "사용법: bash backup/backup_to_workspace.sh {dry-run|once|loop}" >&2
    exit 1
    ;;
esac
