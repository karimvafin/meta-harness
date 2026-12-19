#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help && $# == 1 ]]; then
    printf 'Usage: sudo bash %s <full commit SHA from my_branch>\n' "$0"
    exit 0
fi
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] ||
    fail "Usage: sudo bash $0 <full commit SHA from my_branch>"
[[ $EUID == 0 ]] || fail "Run this installer as root."
[[ -r /etc/os-release ]] || fail "This installer requires Ubuntu."
. /etc/os-release
[[ ${ID:-} == ubuntu ]] || fail "This installer requires Ubuntu."

# Serialize setup on this host, including package and environment installation.
exec 9>/run/lock/meta-harness-setup.lock
flock 9

packages=()
for package in bubblewrap ca-certificates curl git tmux xz-utils; do
    case $package in
        git|tmux) command -v "$package" >/dev/null && continue ;;
    esac
    status=$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)
    [[ $status == 'install ok installed' ]] || packages+=("$package")
done

docker_engine=docker.io
docker_compose=docker-compose-v2
docker_buildx=docker-buildx
if [[ $(dpkg-query -W -f='${Status}' docker-ce-cli 2>/dev/null || true) == 'install ok installed' ]]; then
    docker_engine=docker-ce
    docker_compose=docker-compose-plugin
    docker_buildx=docker-buildx-plugin
fi
if ! command -v docker >/dev/null || ! command -v dockerd >/dev/null; then
    packages+=("$docker_engine")
fi
docker compose version >/dev/null 2>&1 || packages+=("$docker_compose")
docker buildx version >/dev/null 2>&1 || packages+=("$docker_buildx")

if (( ${#packages[@]} )); then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
fi

account=meta-harness
if ! id "$account" >/dev/null 2>&1; then
    useradd --create-home --user-group --shell /bin/bash "$account"
fi
IFS=: read -r _ _ account_uid _ _ account_home _ < <(getent passwd "$account")
[[ $account_uid != 0 && $account_home == /* && $account_home != / ]] ||
    fail "Expected a non-root $account account with a home directory."

if [[ " $(id -Gn "$account") " != *' docker '* ]]; then
    usermod -aG docker "$account"
fi
systemctl enable --now docker

cd /
runuser -u "$account" -- env -i HOME="$account_home" USER="$account" LOGNAME="$account" \
    PATH="$account_home/.local/bin:/usr/bin:/bin" bash -s -- "$1" 9>&- <<'ACCOUNT_SETUP'
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

commit=$1
repo=https://github.com/karimvafin/meta-harness.git
checkout="$HOME/meta-harness"
branch=my_branch

if [[ ! -e $checkout && ! -L $checkout ]]; then
    staging=$(mktemp -d "$HOME/.meta-harness-clone.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    git clone --no-checkout --single-branch --branch "$branch" "$repo" "$staging/checkout"
    git -C "$staging/checkout" merge-base --is-ancestor "$commit" "origin/$branch" ||
        fail "Commit $commit is outside $repo's $branch history."
    git -C "$staging/checkout" checkout --detach "$commit"
    mv -T --no-clobber -- "$staging/checkout" "$checkout"
fi

[[ ! -L $checkout && -d $checkout/.git ]] ||
    fail "Expected a Git checkout at $checkout."
[[ $(git -C "$checkout" config --get remote.origin.url) == "$repo" ]] ||
    fail "Expected origin $repo at $checkout."
[[ $(git -C "$checkout" rev-parse HEAD) == "$commit" ]] ||
    fail "Existing checkout at $checkout is at a different commit. Expected $commit."

project="$checkout/reference_examples/terminal_bench_2"
[[ -f $project/uv.lock ]] || fail "Missing dependency lockfile at $project/uv.lock."

docker --host unix:///var/run/docker.sock info >/dev/null ||
    fail "Could not access the local Docker engine as $USER."
docker compose version
docker buildx version

cd "$HOME"
if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/install.sh |
        UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
fi
if ! command -v codex >/dev/null; then
    curl -fsSL https://chatgpt.com/codex/install.sh |
        CODEX_INSTALL_DIR="$HOME/.local/bin" CODEX_NON_INTERACTIVE=1 sh
fi

uv python install 3.12
cd "$project"
uv sync --locked --managed-python --python 3.12
git --version
tmux -V
codex --version
# Exercise Ubuntu's Bubblewrap setup as the proposer user before running benchmarks.
codex sandbox -c 'sandbox_mode="workspace-write"' -- /bin/true ||
    fail "Codex sandbox startup failed as $USER. Check /usr/bin/bwrap and the bwrap-userns-restrict AppArmor profile."
uv --version
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12); print(sys.version)'
.venv/bin/harbor --help >/dev/null
.venv/bin/python -B -m unittest -v \
    tests.test_meta_harness.AgentClassValidationTests \
    tests.test_meta_harness.TimeoutWiringTests

printf '\nMeta-Harness is ready at %s (%s).\n' "$PWD" "$commit"
printf 'Switch accounts with: su - meta-harness\n'
printf 'If needed, add tools to PATH: export PATH="$HOME/.local/bin:$PATH"\n'
printf 'Sign in with: codex login --device-auth\n'
printf 'Configure VULTR_INFERENCE_API_KEY and set HARBOR_ENVIRONMENT=docker in the project .env.\n'
printf 'Open tmux and launch from the directory above.\n'
ACCOUNT_SETUP
