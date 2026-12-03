#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test ! -e probes/usb_observer.c
test ! -e probes/usb_observer.so
patch -s -o probes/usb_observer.c "$handoff_job/probes/usb_observer.c" pi/usb_observer.patch
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -fPIC -shared -o probes/usb_observer.so probes/usb_observer.c -ldl -pthread
sha256sum probes/usb_observer.{c,so} > raw/usb_observer.sha256
