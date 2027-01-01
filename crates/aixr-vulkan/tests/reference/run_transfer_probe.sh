#!/usr/bin/env sh
# Explicit software-only regression; physical use requires user-selected UUIDs.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
cd "$root"
uuid=$(cargo run --locked --quiet -p aixr-vulkan --example physical_transfer_probe -- --list | awk -F '\t' '$1=="device" && $3=="SoftwareCpu"{print $2;exit}')
test -n "$uuid"
if cargo run --locked --quiet -p aixr-vulkan --example physical_transfer_probe -- --uuid "$uuid" --samples 3 --max-bytes 256 >/dev/null 2>&1; then
  echo "strict physical policy accepted software" >&2; exit 1
fi
log=$(mktemp); trap 'rm -f "$log"' EXIT HUP INT TERM
cargo run --locked --quiet -p aixr-vulkan --example physical_transfer_probe -- --allow-software --uuid "$uuid" --samples 3 --max-bytes 65536 > "$log"
cat "$log"
awk -F '\t' '
$1=="route" && $6=="native_same_context" { if ($4!=$5) exit 1; same++ }
$1=="route" && $6=="explicit_host_staged" { if ($4==$5) exit 1; staged++ }
$1=="summary" {if($3!=209664 || $5!="false" || $7!=0)exit 1; valid=1}
END {if(same!=3 || staged!=6 || !valid)exit 1}' "$log"
