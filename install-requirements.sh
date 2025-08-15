#!/bin/bash

if [ -z "$1" ]; then
    echo "No requirements file provided"
    echo "Usage: $0 path/to/requirements.txt"
    exit 1
fi

pip install -qr "$1"

exit 0
