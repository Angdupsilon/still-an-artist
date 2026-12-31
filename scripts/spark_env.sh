# Keeps everything a run writes inside the folder that holds code/, the only place we may write on the
# shared Sparks. Source it first:  . scripts/spark_env.sh
[ -f scripts/spark_env.sh ] || { echo "source this from the code folder"; return 1; }
HERE=$(dirname "$PWD")  # the folder that holds code/
export HF_HOME=$HERE/cache/huggingface TORCH_HOME=$HERE/cache/torch TMPDIR=$HERE/tmp
export UV_CACHE_DIR=$HERE/cache/uv PIP_CACHE_DIR=$HERE/cache/pip XDG_CACHE_HOME=$HERE/cache
export MPLCONFIGDIR=$HERE/cache/matplotlib MESA_SHADER_CACHE_DIR=$HERE/cache/mesa
export CUDA_CACHE_PATH=$HERE/cache/cuda __GL_SHADER_DISK_CACHE_PATH=$HERE/cache/gl
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 MUJOCO_GL=egl
export PYTHON=$HERE/venv/bin/python DATA=$HERE/data RUNS=$HERE/runs
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
