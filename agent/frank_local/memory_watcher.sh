#!/usr/bin/env bash
# memory_watcher.sh - a tiny monitor for the control plane
# The control plane sources this script on start; it logs a status line
# to /tmp/memory_watch.log every minute.

# Grab the free-memory line from `free -h` and turn it into a single line
# that the control plane can log.  We use date + a short label so the
# control plane can keep a simple time-stamped log.
free -h | grep Mem | awk '{print "memory_watch: " $4, $2, $1, $0}' > /tmp/memory_watch.log

# Exit 0 to signal success
exit 0
