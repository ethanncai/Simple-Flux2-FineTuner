#!/usr/bin/env bash
# Replace root /swapfile with a 64G swap file on /home (root / is too small for 64G).
# Run: sudo bash scripts/setup_64g_swap.sh
set -euo pipefail

readonly OLD_SWAP=/swapfile
readonly NEW_SWAP=/home/swapfile
readonly SIZE_G=64
readonly NEED_EXTRA_G=4

if [[ "$(id -u)" -ne 0 ]]; then
  echo "ERROR: run as root, e.g.: sudo bash $0" >&2
  exit 1
fi

avail_kb="$(df -P /home | awk 'NR==2 {print $4}')"
avail_g="$((avail_kb / 1024 / 1024))"
need_g="$((SIZE_G + NEED_EXTRA_G))"
if [[ "${avail_g}" -lt "${need_g}" ]]; then
  echo "ERROR: /home needs at least ${need_g} GiB free for ${SIZE_G}G swap + margin; have ~${avail_g} GiB." >&2
  exit 1
fi

if swapon --show | awk 'NR>1 {print $1}' | grep -qx "${OLD_SWAP}"; then
  swapoff "${OLD_SWAP}"
fi
rm -f "${OLD_SWAP}"

if swapon --show | awk 'NR>1 {print $1}' | grep -qx "${NEW_SWAP}"; then
  swapoff "${NEW_SWAP}"
fi
rm -f "${NEW_SWAP}"

if fallocate -l "${SIZE_G}G" "${NEW_SWAP}"; then
  :
else
  echo "[setup_64g_swap] fallocate failed, using dd (slower)..." >&2
  dd if=/dev/zero of="${NEW_SWAP}" bs=1M count=$((SIZE_G * 1024)) status=progress conv=fsync
fi

chmod 600 "${NEW_SWAP}"
mkswap "${NEW_SWAP}"
swapon "${NEW_SWAP}"

backup="/etc/fstab.bak.$(date +%Y%m%d%H%M%S)"
cp -a /etc/fstab "${backup}"
echo "[setup_64g_swap] fstab backup: ${backup}"

if grep -qE '^[[:space:]]*/swapfile[[:space:]]' /etc/fstab; then
  sed -i 's|^[[:space:]]*/swapfile[[:space:]]|/home/swapfile |' /etc/fstab
elif ! grep -qE '^[[:space:]]*/home/swapfile[[:space:]]' /etc/fstab; then
  echo "/home/swapfile none swap sw 0 0" >> /etc/fstab
fi

echo "--- swapon --show ---"
swapon --show
echo "--- free -h ---"
free -h
echo "Done. Reboot will keep this swap via /etc/fstab."
