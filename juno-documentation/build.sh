#!/usr/bin/env bash
#
# build.sh -- makes sure a suitable Node.js and the MyST CLI are available, builds
# this book into a static HTML site under _build/html, and serves it locally.
#
# Usage:
#   ./build.sh              build the static site AND serve it locally
#   ./build.sh build-only   build the static site, do not start a server
#   ./build.sh serve        start myst's live-reloading dev/preview server
#   ./build.sh clean        remove build artifacts
#
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}==>${NC} $1"; }
warn()  { echo -e "${YELLOW}==>${NC} $1"; }
error() { echo -e "${RED}==>${NC} $1" >&2; }

# ---------------------------------------------------------------------------
# 1. jwebserver (the JDK's static file server, JDK 18+): only used for the local preview server.
# ---------------------------------------------------------------------------
WEBSERVER_BIN="$(command -v jwebserver 2>/dev/null || true)"
if [ -z "$WEBSERVER_BIN" ] && [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/jwebserver" ]; then
    WEBSERVER_BIN="$JAVA_HOME/bin/jwebserver"
fi
if [ -z "$WEBSERVER_BIN" ] && command -v java >/dev/null 2>&1; then
    _java_dir="$(dirname "$(readlink -f "$(command -v java)")")"
    [ -x "$_java_dir/jwebserver" ] && WEBSERVER_BIN="$_java_dir/jwebserver"
fi

# ---------------------------------------------------------------------------
# 2. Node.js and the myst CLI.
#    mystmd runs on Node.js and needs Node >= 22 and npm >= 10 (both the npm
#    package and the pip wrapper). Many distributions ship an older Node, so
#    this script never relies on the system one being new enough: if it is not,
#    a private Node 22 is downloaded (checksum-verified) into the cache below.
#    The myst CLI itself is installed, pinned, into the same cache, so the build
#    does not depend on a global `npm install -g` or on root rights.
#
#    Overrides: JUNO_DOCS_CACHE (cache dir), MYST_VERSION (mystmd version).
# ---------------------------------------------------------------------------
CACHE_DIR="${JUNO_DOCS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/juno-docs}"
MYST_VERSION="${MYST_VERSION:-1.14.0}"
NODE_MIN_MAJOR=22
NPM_MIN_MAJOR=10
NODE_DIST="https://nodejs.org/dist/latest-v${NODE_MIN_MAJOR}.x"

major() { "$@" 2>/dev/null | sed -E 's/^v?([0-9]+).*/\1/' ; }

node_is_usable() {
    command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 || return 1
    local n m
    n="$(major node --version)"; m="$(major npm --version)"
    [ -n "$n" ] && [ -n "$m" ] && [ "$n" -ge "$NODE_MIN_MAJOR" ] && [ "$m" -ge "$NPM_MIN_MAJOR" ]
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

install_private_node() {
    local os arch ext
    case "$(uname -s)" in
        Linux)  os=linux ;;
        Darwin) os=darwin ;;
        *) error "Unsupported OS $(uname -s): install Node.js >= ${NODE_MIN_MAJOR} yourself and re-run."; exit 1 ;;
    esac
    case "$(uname -m)" in
        x86_64|amd64)  arch=x64 ;;
        aarch64|arm64) arch=arm64 ;;
        *) error "Unsupported CPU $(uname -m): install Node.js >= ${NODE_MIN_MAJOR} yourself and re-run."; exit 1 ;;
    esac
    ext=tar.gz
    [ "$os" = linux ] && command -v xz >/dev/null 2>&1 && ext=tar.xz

    command -v curl >/dev/null 2>&1 || { error "curl is required to download Node.js."; exit 1; }
    mkdir -p "$CACHE_DIR"
    local sums line file sum tmp
    sums="$(curl -fsSL "$NODE_DIST/SHASUMS256.txt")" || { error "Cannot reach $NODE_DIST"; exit 1; }
    line="$(printf '%s\n' "$sums" | grep -E " node-v[0-9.]+-${os}-${arch}\.${ext}\$" | head -1)"
    [ -n "$line" ] || { error "No Node.js ${NODE_MIN_MAJOR} build for ${os}-${arch} at $NODE_DIST"; exit 1; }
    sum="${line%% *}"; file="${line##* }"

    if [ -x "$CACHE_DIR/${file%.tar.*}/bin/node" ]; then
        NODE_HOME="$CACHE_DIR/${file%.tar.*}"
        return
    fi
    warn "System Node.js is missing or too old for myst (needs >= ${NODE_MIN_MAJOR}, npm >= ${NPM_MIN_MAJOR})."
    info "Downloading a private ${file} into $CACHE_DIR (system Node.js is left untouched)..."
    tmp="$CACHE_DIR/$file.part"
    curl -fL --progress-bar -o "$tmp" "$NODE_DIST/$file"
    if [ "$(sha256_of "$tmp")" != "$sum" ]; then
        rm -f "$tmp"
        error "Checksum mismatch for $file; download discarded."
        exit 1
    fi
    tar -xf "$tmp" -C "$CACHE_DIR"
    rm -f "$tmp"
    NODE_HOME="$CACHE_DIR/${file%.tar.*}"
}

NODE_HOME=""
if node_is_usable; then
    info "Using system Node.js $(node --version), npm $(npm --version)"
else
    # Reuse an already downloaded private Node before going to the network.
    for d in "$CACHE_DIR"/node-v"${NODE_MIN_MAJOR}".*; do
        [ -x "$d/bin/node" ] && NODE_HOME="$d"
    done
    [ -n "$NODE_HOME" ] || install_private_node
    export PATH="$NODE_HOME/bin:$PATH"
    info "Using private Node.js $(node --version), npm $(npm --version) from $NODE_HOME"
fi

MYST_PREFIX="$CACHE_DIR/mystmd-$MYST_VERSION"
MYST="$MYST_PREFIX/node_modules/.bin/myst"
if [ ! -x "$MYST" ]; then
    info "Installing mystmd@$MYST_VERSION into $MYST_PREFIX ..."
    mkdir -p "$MYST_PREFIX"
    npm install --prefix "$MYST_PREFIX" --no-audit --no-fund --loglevel=error "mystmd@$MYST_VERSION"
fi
myst() { "$MYST" "$@"; }
info "Using myst $(myst --version 2>/dev/null | tail -1)"

# ---------------------------------------------------------------------------
# 3. Handle subcommands.
# ---------------------------------------------------------------------------
# The book theme always links ${BASE_URL}/favicon.ico and ignores the
# site.options.favicon setting in myst.yml, so the MyST default icon would
# show. Swap in the Juno icon after every build.
juno_favicon() {
    if [ -f favicon.ico ] && [ -d _build/html ]; then
        cp favicon.ico _build/html/favicon.ico
        info "Juno favicon copied to _build/html/favicon.ico"
    fi
}

ACTION="${1:-build}"

case "$ACTION" in
    clean)
        info "Removing _build/ ..."
        rm -rf _build
        info "Clean."
        ;;
    serve)
        info "Starting MyST live preview server (Ctrl+C to stop)..."
        myst start
        ;;
    build-only)
        info "Building static HTML site..."
        myst build --html --ci
        juno_favicon
        if [ ! -f "_build/html/index.html" ]; then
            error "Build finished but _build/html/index.html is missing -- something went wrong upstream."
            exit 1
        fi
        info "Done. Static site written to: $(pwd)/_build/html"
        ;;
    build|"")
        info "Building static HTML site..."
        myst build --html --ci
        juno_favicon
        echo

        if [ ! -f "_build/html/index.html" ]; then
            error "Build finished but _build/html/index.html is missing -- something went wrong upstream."
            exit 1
        fi
        info "Static site written to: $(pwd)/_build/html"

        if [ -z "$WEBSERVER_BIN" ]; then
            warn "jwebserver (JDK 18+) not found: no preview server. Open _build/html/index.html or run '$0 serve'."
            exit 0
        fi

        # Pick a free port starting at 8000, so re-runs don't collide with a
        # server left over from a previous run (a common cause of
        # "Unable to connect" -- the port was already taken, not actually free).
        PORT=8000
        while (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
            PORT=$((PORT + 1))
        done

        info "Starting a local preview server on http://127.0.0.1:${PORT} (Ctrl+C to stop)"
        echo "    (binding to 127.0.0.1 explicitly -- if you're on a remote box/VM/container,"
        echo "     use 'http://localhost:${PORT}' from a browser on the SAME machine, or set up"
        echo "     port forwarding, e.g. 'ssh -L ${PORT}:localhost:${PORT} user@host')"
        echo
        exec "$WEBSERVER_BIN" --bind-address 127.0.0.1 --port "$PORT" --directory "$(pwd)/_build/html"
        ;;
    *)
        error "Unknown action: $ACTION"
        error "Usage: $0 [build|build-only|serve|clean]"
        exit 1
        ;;
esac
