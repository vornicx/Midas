#!/bin/sh
# What the installer app runs. `begin` works in the background, so the app can show progress and ask for the `state`.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
folder="${HOME:?}/.midas"
uv="$folder/bin/uv"
log="$folder/install.log"
state="$folder/install.state"
what=${MIDAS_SPEC:-"midas-memory[mcp,local]"}

midas() {
    "$("$uv" tool dir --bin)/midas" "$@"
}

case "${1:-}" in
installed)
    if [ -x "$uv" ] && [ -x "$("$uv" tool dir --bin)/midas" ]; then echo yes; else echo no; fi
    ;;
begin)
    mkdir -p "$folder"
    echo working >"$state"
    (
        if sh "$here/install.sh" install; then echo done >"$state"; else echo failed >"$state"; fi
    ) >"$log" 2>&1 </dev/null &
    ;;
state)
    cat "$state"
    ;;
install)
    mkdir -p "$folder/bin"
    cp "$here/uv" "$uv.new"
    chmod 755 "$uv.new"
    mv -f "$uv.new" "$uv"
    "$uv" tool install --system-certs --no-cache --python 3.13 --upgrade --force "$what"
    # Only typing `midas` in a terminal needs this. With the PATH of a new terminal: uv trusts the one it is given.
    PATH=/usr/bin:/bin:/usr/sbin:/sbin "$uv" tool update-shell || true
    midas app --icon
    ;;
open)
    midas app
    ;;
remove)
    midas uninstall
    "$uv" tool uninstall midas-memory
    rm -f "$uv" "$log" "$state"
    ;;
*)
    echo "usage: install.sh installed|begin|state|install|open|remove" >&2
    exit 2
    ;;
esac
