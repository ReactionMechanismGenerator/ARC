#!/usr/bin/env bash
set -euo pipefail

# ── defaults ───────────────────────────────────────────────────────────────
MODE="path"           # or "conda"
TSGCN_CUDA_REQ=""
FORCE_CPU=false
SUPPORTED_CUDA="9.2 10.1 10.2 11.0"  # the CUDA versions offered for PyTorch 1.7.1

is_supported_cuda() {  # version
  local v
  for v in $SUPPORTED_CUDA; do
    [[ "$1" == "$v" ]] && return 0
  done
  return 1
}

# ── parse flags ────────────────────────────────────────────────────────────
TEMP=$(getopt -o h --long cuda:,cpu,conda,path,help -- "$@")
eval set -- "$TEMP"
while true; do
  case "$1" in
    --cuda)
      TSGCN_CUDA_REQ="$2"
      shift 2
      ;;
    --cpu)
      FORCE_CPU=true
      shift
      ;;
    --conda)
      MODE="conda"
      shift
      ;;
    --path)
      MODE="path"
      shift
      ;;
    -h|--help)
      cat <<EOF
Usage: $0 [--cuda <${SUPPORTED_CUDA// /|}>] [--cpu] [--conda|--path] [--help]

  --cuda   request a specific CUDA version (overrides auto-detect)
  --cpu    force a CPU-only install
  --conda  install hooks into conda activate/deactivate
  --path   append TS-GCN to ~/.bashrc
  -h       this help
EOF
      exit 0
      ;;
    --) shift; break ;;
    *) echo "Invalid flag: $1" >&2; exit 1 ;;
  esac
done

# ── determine CUDA vs CPU ───────────────────────────────────────────────────
CUDA="cpuonly"
CUDA_VERSION="cpu"
VER=""
if [[ -n "$TSGCN_CUDA_REQ" ]]; then
  if ! is_supported_cuda "$TSGCN_CUDA_REQ"; then
    echo "Error: unsupported --cuda version: $TSGCN_CUDA_REQ" >&2
    exit 1
  fi
  VER="$TSGCN_CUDA_REQ"
elif ! $FORCE_CPU; then
  if command -v nvcc &>/dev/null; then
    # Works with both GNU and BSD tools (grep -P is GNU-only).
    FOUND=$(nvcc --version 2>/dev/null | sed -nE 's/.*release ([0-9]+\.[0-9]+).*/\1/p' | head -n1) || FOUND=""
    if is_supported_cuda "$FOUND"; then
      VER="$FOUND"
    else
      echo "⚠️  nvcc reports CUDA ${FOUND:-(unreadable version)}, but TS-GCN supports only" \
           "${SUPPORTED_CUDA// /, }. Installing the CPU build; use --cuda <version> to ask for a GPU build." >&2
    fi
  elif command -v nvidia-smi &>/dev/null; then
    # nvidia-smi gives the driver version, which is not a CUDA toolkit version.
    echo "⚠️  Found an NVIDIA GPU but no CUDA toolkit (nvcc). Installing the CPU build;" \
         "use --cuda <version> to ask for a GPU build (${SUPPORTED_CUDA// /, })." >&2
  fi
fi
if [[ -n "$VER" ]]; then
  CUDA="cudatoolkit=$VER"
  CUDA_VERSION="cu${VER/./}"
fi

echo "→ Installing with $CUDA on platform $CUDA_VERSION"

# ── functions ─────────────────────────────────────────────────────────────
write_hook() {  # env_name  repo_path
  local env="$1" repo="$2"
  $COMMAND_PKG env list | awk '{print $1}' | grep -qx "$env" || return 0
  if [[ $COMMAND_PKG == micromamba ]]; then
    prefix="$(micromamba info --base)/envs/$env"
  else
    prefix="$(conda info --base)/envs/$env"
  fi
  act_dir="$prefix/etc/conda/activate.d"
  deact_dir="$prefix/etc/conda/deactivate.d"
  mkdir -p "$act_dir" "$deact_dir"
  act="$act_dir/zzz-tsgcn.sh"
  deact="$deact_dir/zzz-tsgcn.sh"
  rm -f "$act" "$deact"

  # --- activation hook -----------------------------------------------------
  # Unquoted delimiter: $repo and $(date) expand at write time; runtime
  # variables are escaped so they expand at activation time.
  cat <<ACTHOOK >"$act"
# TS-GCN hook – $(date +%F)
export TSGCN_ROOT="$repo"
case ":\${PYTHONPATH:-}:" in
  *":\$TSGCN_ROOT:"*) ;;
  *) export PYTHONPATH="\$TSGCN_ROOT\${PYTHONPATH:+:\$PYTHONPATH}" ;;
esac
# Ensure the conda env's libstdc++ (with GLIBCXX_3.4.29, required by scipy) is
# found before the system /lib64 one, which is older on some hosts (zeus).
export LD_LIBRARY_PATH="\$CONDA_PREFIX/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
ACTHOOK

  # --- deactivation hook ---------------------------------------------------
  cat <<'DEACTHOOK' >"$deact"
_strip() { local n=":$1:"; local s=":$2:"; echo "${s//$n/:}" | sed 's/^://;s/:$//'; }
export PYTHONPATH=$(_strip "$TSGCN_ROOT" ":${PYTHONPATH:-}:")
unset TSGCN_ROOT
DEACTHOOK

  echo "🔗 PYTHONPATH hook refreshed in $env"
}

# ── locate and enter repo root ────────────────────────────────────────────
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
if ARC_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null); then
    :  # got it
else
    ARC_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
fi
CLONE_ROOT="$(dirname "$ARC_ROOT")"
cd "$CLONE_ROOT" || exit 1
echo "📂  Clone root: $CLONE_ROOT"

# ── choose fastest Conda frontend and init shell ---------------------------
if command -v micromamba &>/dev/null; then
  COMMAND_PKG=micromamba
elif command -v mamba &>/dev/null; then
  COMMAND_PKG=mamba
else
  COMMAND_PKG=conda
fi

# Shell hook
source "$SCRIPT_DIR/shell_init.sh"
arc_shell_init

# ── clone or update TS-GCN ------------------------------------------------
if [[ -d TS-GCN ]]; then
  cd TS-GCN && git fetch origin && git checkout main && git pull
else
  git clone https://github.com/ReactionMechanismGenerator/TS-GCN && cd TS-GCN
fi

# ── PATH vs. hooks mode ---------------------------------------------------
if [[ $MODE == path ]]; then
  GCN_LINE="export PYTHONPATH=\$PYTHONPATH:$(pwd)"
  grep -Fqx "$GCN_LINE" ~/.bashrc || {
    echo "$GCN_LINE" >> ~/.bashrc
    echo "✔️ Added TS-GCN path to ~/.bashrc"
  }
fi

CORE_PKGS=(
  python=3.8
  numpy
  matplotlib-base
  pandas
  scikit-learn
  hyperopt
  h5py
  psutil
  rdkit
  scipy
  openbabel
  py3dmol
  glew
  pymol-open-source
  pyyaml
  seaborn
  tqdm
  xlrd
  xlwt
)


# ── inline env creation & unified PyTorch install --------------------------
if $COMMAND_PKG env list | awk '{print $1}' | grep -qx ts_gcn; then
  $COMMAND_PKG env update -n ts_gcn \
    -c schrodinger -c conda-forge \
    --channel-priority flexible \
    "${CORE_PKGS[@]}" \
    --prune -y
else
  $COMMAND_PKG env create -n ts_gcn \
    -c schrodinger -c conda-forge \
    --channel-priority flexible \
    "${CORE_PKGS[@]}" \
    -y
fi
  # 2) activate it - we set +u to avoid printing variable names
  #    that are not set yet
  set +u; $COMMAND_PKG activate ts_gcn; set -u

  # 3) pip‐install exactly the CPU or CUDA wheels (no ROCm on that index)
  WHEEL=https://download.pytorch.org/whl/torch_stable.html
  if [[ $CUDA_VERSION == cpu ]]; then
pip install torch==1.7.1+cpu torchvision==0.8.2+cpu torchaudio==0.7.2 -f $WHEEL
  else
    pip install torch==1.7.1+${CUDA_VERSION} \
                torchvision==0.8.2+${CUDA_VERSION} \
                torchaudio==0.7.2+${CUDA_VERSION} \
      -f $WHEEL
  fi
  # for PyG wheels use the official PyG index—with a real '+' in the URL
  TORCH_VER=1.7.1
  WHEEL_URL="https://pytorch-geometric.com/whl/torch-${TORCH_VER}+${CUDA_VERSION}.html"


  # install ONLY the prebuilt binaries, never fall back to source
  pip install torch-scatter     -f "$WHEEL_URL" --only-binary torch-scatter
  pip install torch-sparse      -f "$WHEEL_URL" --only-binary torch-sparse
  pip install torch-cluster     -f "$WHEEL_URL" --only-binary torch-cluster
  pip install torch-spline-conv -f "$WHEEL_URL" --only-binary torch-spline-conv

  # finally the meta-package (this one can install from PyPI).
  # Pin to the torch-1.7.1-compatible 1.x line: torch-geometric 2.x requires
  # torch>=2.0 (it imports torch.utils._pytree, absent in 1.7.1), so an unpinned
  # install pulls the latest (2.6.x) and breaks TS-GCN with ModuleNotFoundError.
  pip install "torch-geometric==1.7.2"
  echo "✅ ts_gcn environment ready"

# ── write hooks into conda envs if required -------------------------------
if [[ $MODE == conda ]]; then
  write_hook ts_gcn "$(pwd)"
  if $COMMAND_PKG env list | awk '{print $1}' | grep -qx arc_env; then
    write_hook arc_env "$(pwd)"
  fi
fi

echo "✅ TS-GCN installation complete."
