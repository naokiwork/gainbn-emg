#!/usr/bin/env bash
# Download the UCI "EMG data for gestures" dataset (CC BY 4.0) into data/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ ! -d data/raw/EMG_data_for_gestures-master ]; then
  curl -fL -o data/raw/emg.zip "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
  unzip -q -o data/raw/emg.zip -d data/raw
  rm data/raw/emg.zip
fi
echo "subjects: $(ls -d data/raw/EMG_data_for_gestures-master/[0-9]* | wc -l | tr -d ' ')"
