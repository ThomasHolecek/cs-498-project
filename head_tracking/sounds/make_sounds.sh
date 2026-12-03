#!/usr/bin/env bash
# Remakes the three mode sounds with the Mac's own voice (clearer than the ones in the repo).
# Run on a Mac, from this folder:   bash make_sounds.sh
# To change what the robot says, edit the words below. Keep the file names.
set -e
cd "$(dirname "$0")"
say -o following.wav     --data-format=LEI16@22050 "Following"
say -o stopped.wav       --data-format=LEI16@22050 "Stopped"
say -o not_following.wav --data-format=LEI16@22050 "Not following"
echo "done. Copy this sounds folder to the robot next to k1_head_server.py."
