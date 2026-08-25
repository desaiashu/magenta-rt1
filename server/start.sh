#!/bin/bash

# Define your paths clearly
NODE_BIN="/home/tosh/.nvm/versions/node/v22.16.0/bin/node"
VITE_JS="/home/tosh/magenta-realtime/server/node_modules/vite/bin/vite.js"
PYTHON_BIN="/home/tosh/.conda/envs/magenta-rt/bin/python"

# 1. Start Python API
$PYTHON_BIN /home/tosh/magenta-realtime/server/api.py &

# 2. Wait for API
sleep 2

# 3. Start Vite by calling Node directly on the script
# This bypasses the need for 'npx' to look up 'node' in the PATH
cd /home/tosh/magenta-realtime/server && exec $NODE_BIN $VITE_JS --port 5173

