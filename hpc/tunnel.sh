#!/bin/bash
# 本地 -> 登录节点 -> GPU 计算节点 的端口转发
# 用法: bash hpc/tunnel.sh <user@login-host> <gpu-node> [remote_port] [local_port]
# 例:   bash hpc/tunnel.sh me@login.hpc.edu gpu-0123 8000 8000

LOGIN=${1:?login host required}
NODE=${2:?gpu node required (see squeue)}
REMOTE_PORT=${3:-8000}
LOCAL_PORT=${4:-8000}

echo "forward localhost:${LOCAL_PORT} -> ${NODE}:${REMOTE_PORT} via ${LOGIN}"
ssh -N \
    -o ServerAliveInterval=60 \
    -o ExitOnForwardFailure=yes \
    -L "${LOCAL_PORT}:${NODE}:${REMOTE_PORT}" \
    "${LOGIN}"
