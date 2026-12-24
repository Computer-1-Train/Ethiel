#!/usr/bin/env bash
# Exercise the installer against fake GitHub and Git commands. No network writes.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/bin" "$work/state"
export FIXTURE_STATE="$work/state"
export FIXTURE_SHA=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
python3 - "$work/installer.sh" <<'PY'
from pathlib import Path
import sys
workflow = Path('.github/workflows/install-hello-workflows.yml').read_text()
body = workflow.split('        run: |\n', 1)[1]
assert all(not line or line.startswith(' ' * 10) for line in body.splitlines())
Path(sys.argv[1]).write_text('\n'.join(line[10:] for line in body.splitlines()) + '\n')
PY
bash -n "$work/installer.sh"
cat > "$work/bin/gh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == api && "$GH_TOKEN" == fixture-only ]]
endpoint=$2
if [[ "$endpoint" == user ]]; then
  echo "${FIXTURE_OWNER:-Ethiel-train}"
  exit
fi
if [[ "$endpoint" == --method ]]; then
  [[ "$3" == GET && "$5" == -f && "$6" == ref=main ]]
  [[ "$4" =~ ^repos/Ethiel-train/(Computer-[0-9]+)/contents/\.github/workflows/hello\.yml$ ]]
  name=${BASH_REMATCH[1]}
  if [[ -f "$FIXTURE_STATE/$name" ]]; then
    jq -n --arg content "$(base64 -w0 "$FIXTURE_STATE/$name")" '{type:"file",encoding:"base64",content:$content}'
  else
    echo 'gh: Not Found (HTTP 404)' >&2
    exit 1
  fi
else
  [[ "$endpoint" =~ ^repos/Ethiel-train/(Computer-[0-9]+)$ ]]
  name=${BASH_REMATCH[1]}
  printf '{"owner":{"login":"Ethiel-train"},"name":"%s","visibility":"public","fork":false,"archived":false,"disabled":false,"default_branch":"main"}\n' "$name"
fi
SH
cat > "$work/bin/git" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
case "$1" in
  check-ref-format) [[ "$2" == refs/heads/main ]];;
  init) [[ "$2" == -q && "$3" == --initial-branch=main ]]; mkdir -p "$4";;
  -c)
    [[ "$2" == credential.helper= && "$3" == ls-remote ]]
    for arg in "$@"; do
      if [[ "$arg" =~ ^https://github\.com/Ethiel-train/(Computer-[0-9]+)\.git$ ]]; then
        name=${BASH_REMATCH[1]}; break
      fi
    done
    [[ -n "$name" ]]
    if [[ -e "$FIXTURE_STATE/$name" || "${FIXTURE_CONFLICT:-}" == "$name" ]]; then
      printf '%s\trefs/heads/main\n' "$FIXTURE_SHA"
    elif [[ "$4" == --exit-code ]]; then
      exit 2
    fi;;
  -C)
    dir=$2
    shift 2
    case "$1" in
      add) [[ "$2" == -- && "$3" == .github/workflows/hello.yml && -f "$dir/$3" ]];;
      rev-parse) [[ "$2" == HEAD ]]; echo "$FIXTURE_SHA";;
      -c)
        if [[ "$2" == user.name=* ]]; then
          [[ "$5" == commit && "$6" == -qm ]]
        else
          [[ "$2" == credential.helper= && "$3" == push && "$5" == HEAD:refs/heads/main ]]
          [[ "$4" =~ ^https://github\.com/Ethiel-train/(Computer-[0-9]+)\.git$ ]]
          name=${BASH_REMATCH[1]}
          [[ ! -e "$FIXTURE_STATE/$name" ]]
          printf '%s\n' "$name" >> "$FIXTURE_STATE/writes"
          if [[ "${FIXTURE_REJECT:-}" == "$name" ]]; then exit 1; fi
          cp "$dir/.github/workflows/hello.yml" "$FIXTURE_STATE/$name"
        fi;;
      *) exit 97;;
    esac;;
  *) exit 98;;
esac
SH
printf '#!/bin/sh\nexit 0\n' > "$work/bin/sleep"
chmod +x "$work/bin/"*
export PATH="$work/bin:$PATH" GH_TOKEN=fixture-only GITHUB_STEP_SUMMARY="$work/summary"
invoke() { APPLY="$1" CONFIRMATION="$2" bash -e -o pipefail "$work/installer.sh" > "$work/output"; }
expect() { grep -Fq "$1" "$work/output"; }
invoke false ''
expect 'Installed 0; already installed 0; ready (dry run) 100; skipped conflicts 0.'
test ! -e "$FIXTURE_STATE/writes"
if invoke true wrong; then echo 'Expected confirmation failure'; exit 1; fi
expect 'The required confirmation is INSTALL-ETHIEL-HELLO.'
export FIXTURE_OWNER=wrong-owner
if invoke true INSTALL-ETHIEL-HELLO; then echo 'Expected owner failure'; exit 1; fi
expect 'GH_TOKEN must authenticate as Ethiel-train.'
unset FIXTURE_OWNER
test ! -e "$FIXTURE_STATE/writes"
export FIXTURE_REJECT=Computer-3
if invoke true INSTALL-ETHIEL-HELLO; then echo 'Expected push rejection'; exit 1; fi
expect 'Computer-3: Stopped: GitHub rejected the push; no automatic retry'
test "$(wc -l < "$FIXTURE_STATE/writes")" -eq 3
test ! -e "$FIXTURE_STATE/Computer-3"
unset FIXTURE_REJECT
export FIXTURE_CONFLICT=Computer-3
if invoke false ''; then echo 'Expected nonempty-repo conflict'; exit 1; fi
expect 'Installed 0; already installed 2; ready (dry run) 97; skipped conflicts 1.'
unset FIXTURE_CONFLICT
invoke true INSTALL-ETHIEL-HELLO
expect 'Installed 98; already installed 2; ready (dry run) 0; skipped conflicts 0.'
test "$(wc -l < "$FIXTURE_STATE/writes")" -eq 101
for i in {1..100}; do cmp "$FIXTURE_STATE/Computer-1" "$FIXTURE_STATE/Computer-$i"; done
grep -Fx '  workflow_dispatch:' "$FIXTURE_STATE/Computer-1" >/dev/null
test "$(grep -Ec '^  [^ ].*:$' "$FIXTURE_STATE/Computer-1")" -eq 2 # dispatch event plus one job
if grep -Eq '^  (push|schedule):' "$FIXTURE_STATE/Computer-1"; then exit 1; fi
invoke true INSTALL-ETHIEL-HELLO
expect 'Installed 0; already installed 100; ready (dry run) 0; skipped conflicts 0.'
test "$(wc -l < "$FIXTURE_STATE/writes")" -eq 101
printf 'Hello installer fixture passed: 100 installs and remote read-backs, safe rerun, conflict detection, confirmation, owner and failure guards.\n'
