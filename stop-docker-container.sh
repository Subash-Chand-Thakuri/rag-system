#!/bin/bash
# 1. Stop the current container
docker compose down

# 2. (Optional) Remove the local directory if you don't need the old data
# WARNING: This deletes your current indexed vectors! 
# If you need them, we would have to migrate them first.
rm -rf qdrant_storage/

# 3. Start it back up with the new volume
docker compose up -d