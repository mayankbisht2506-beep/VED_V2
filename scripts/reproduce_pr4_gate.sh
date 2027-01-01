#!/usr/bin/env bash
# ==============================================================================
# VED_V2 Planck PR4 (NPIPE) Reproducibility Bootstrap Script
# ==============================================================================
# Sets up a clean Python virtual environment, installs exact pinned Python
# dependencies (requirements_pr4.txt), clones upstream lesgourg/class_public at
# patches/CLASS_BASE_COMMIT.txt, applies patches/class_ved_p3.patch, compiles
# and installs patched classy, downloads Planck PR4 NPIPE likelihood data via
# cobaya-install, and runs the CLASS verification gates.
#
# Usage:
#   bash scripts/reproduce_pr4_gate.sh [options]
#
# Options:
#   --env-dir DIR        Python virtualenv path (default: $HOME/cosmo_env)
#   --packages-dir DIR   Cobaya data packages path (default: $HOME/packages)
#   --class-dir DIR      Patched CLASS build path (default: $HOME/class_ved_p3)
#   --skip-data          Skip cobaya-install Planck PR4 data download
#   --run-audit          Also run independent validity checks A, B, D after gates
#   --run-full-gates     Also run full CAMB + CLASS PR4 profile-likelihood gates
#   -h, --help           Show this help message
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_DIR="${ENV_DIR:-${HOME}/cosmo_env}"
PACKAGES_DIR="${PACKAGES_DIR:-${HOME}/packages}"
CLASS_DIR="${CLASS_DIR:-${HOME}/class_ved_p3}"
SKIP_DATA=0
RUN_AUDIT=0
RUN_FULL_GATES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-dir)
      ENV_DIR="$2"; shift 2 ;;
    --packages-dir)
      PACKAGES_DIR="$2"; shift 2 ;;
    --class-dir)
      CLASS_DIR="$2"; shift 2 ;;
    --skip-data)
      SKIP_DATA=1; shift ;;
    --run-audit)
      RUN_AUDIT=1; shift ;;
    --run-full-gates)
      RUN_FULL_GATES=1; shift ;;
    -h|--help)
      sed -n '2,23p' "$0"; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1 ;;
  esac
done

BASE_COMMIT_FILE="${REPO_ROOT}/patches/CLASS_BASE_COMMIT.txt"
PATCH_FILE="${REPO_ROOT}/patches/class_ved_p3.patch"
REQ_FILE="${REPO_ROOT}/requirements_pr4.txt"

if [[ ! -f "${BASE_COMMIT_FILE}" || ! -f "${PATCH_FILE}" || ! -f "${REQ_FILE}" ]]; then
  echo "[ERROR] Missing reproducibility files in ${REPO_ROOT} (patches/ or requirements_pr4.txt)." >&2
  exit 1
fi

CLASS_BASE_COMMIT="$(tr -d '[:space:]' < "${BASE_COMMIT_FILE}")"
NPROC="$(nproc 2>/dev/null || echo 4)"

echo "=============================================================================="
echo "VED_V2 Planck PR4 Reproducibility Bootstrap"
echo "  REPO_ROOT    : ${REPO_ROOT}"
echo "  ENV_DIR      : ${ENV_DIR}"
echo "  PACKAGES_DIR : ${PACKAGES_DIR}"
echo "  CLASS_DIR    : ${CLASS_DIR}"
echo "  CLASS_COMMIT : ${CLASS_BASE_COMMIT}"
echo "=============================================================================="

# 1. Check required system compilers/tools
for tool in git gcc g++ gfortran make python3; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[ERROR] Required system tool '${tool}' not found. Install build-essential and gfortran first." >&2
    exit 1
  fi
done

# 2. Create Python virtual environment and install pinned requirements
if [[ ! -d "${ENV_DIR}" ]]; then
  echo "[1/5] Creating Python virtual environment at ${ENV_DIR}..."
  python3 -m venv "${ENV_DIR}"
else
  echo "[1/5] Using existing Python virtual environment at ${ENV_DIR}."
fi

PY="${ENV_DIR}/bin/python"
PIP="${ENV_DIR}/bin/pip"

echo "[2/5] Installing pinned Python requirements from ${REQ_FILE}..."
"${PIP}" install --upgrade pip setuptools wheel
"${PIP}" install -r "${REQ_FILE}"

# 3. Clone upstream class_public at exact commit, apply VED C-patch, build & install classy
if [[ ! -d "${CLASS_DIR}/.git" ]]; then
  echo "[3/5] Cloning upstream class_public into ${CLASS_DIR}..."
  git clone https://github.com/lesgourg/class_public.git "${CLASS_DIR}"
  git -C "${CLASS_DIR}" checkout "${CLASS_BASE_COMMIT}"
  echo "      Verifying and applying ${PATCH_FILE}..."
  git -C "${CLASS_DIR}" apply --check "${PATCH_FILE}"
  git -C "${CLASS_DIR}" apply "${PATCH_FILE}"
else
  echo "[3/5] Found existing CLASS checkout at ${CLASS_DIR}."
  CURRENT_HEAD="$(git -C "${CLASS_DIR}" rev-parse HEAD)"
  if [[ "${CURRENT_HEAD}" != "${CLASS_BASE_COMMIT}" ]]; then
    echo "[WARN] ${CLASS_DIR} is at ${CURRENT_HEAD}, expected base ${CLASS_BASE_COMMIT}." >&2
  fi
  if git -C "${CLASS_DIR}" diff --quiet; then
    echo "      Working tree is unpatched; applying ${PATCH_FILE}..."
    git -C "${CLASS_DIR}" apply --check "${PATCH_FILE}"
    git -C "${CLASS_DIR}" apply "${PATCH_FILE}"
  else
    echo "      Patch already present in ${CLASS_DIR}."
  fi
fi

echo "      Compiling libclass.a (-j${NPROC}) and installing classy into ${ENV_DIR}..."
make -C "${CLASS_DIR}" -j"${NPROC}" libclass.a
"${PIP}" install --no-deps --no-build-isolation "${CLASS_DIR}"

# 4. Install Planck PR4 (NPIPE) likelihood data via cobaya-install
if [[ "${SKIP_DATA}" -eq 0 ]]; then
  echo "[4/5] Installing Planck PR4 (NPIPE) data packages into ${PACKAGES_DIR}..."
  mkdir -p "${PACKAGES_DIR}"
  "${ENV_DIR}/bin/cobaya-install" \
    planck_2018_lowl.TT \
    planck_2020_lollipop.lowlE \
    planck_2020_hillipop.TTTEEE \
    planckpr4lensing.PlanckPR4Lensing \
    -p "${PACKAGES_DIR}"
else
  echo "[4/5] Skipping cobaya-install (--skip-data)."
fi

# 5. Run CLASS VED verification gates (Gate 1 zero-limit & Gate 2 physics cross-check)
echo "[5/5] Running CLASS VED verification gates (scripts/verify_class_ved_gates.py)..."
cd "${REPO_ROOT}"
"${PY}" -u scripts/verify_class_ved_gates.py

if [[ "${RUN_AUDIT}" -eq 1 ]]; then
  echo "[EXTRA] Running independent validity audit Checks A, B, D..."
  "${PY}" -u scripts/audit_pr4_validity.py --packages-path "${PACKAGES_DIR}" --checks A B D
fi

if [[ "${RUN_FULL_GATES}" -eq 1 ]]; then
  echo "[EXTRA] Running full CAMB + CLASS Planck PR4 profile-likelihood gates..."
  "${PY}" -u scripts/run_camb_pr4_gate.py --packages-path "${PACKAGES_DIR}"
  "${PY}" -u scripts/run_class_p3_pr4_gate.py --packages-path "${PACKAGES_DIR}"
  "${PY}" -u scripts/run_class_thin_drag_bare_gate.py --packages-path "${PACKAGES_DIR}"
fi

echo "=============================================================================="
echo "Bootstrap & verification gates completed successfully!"
echo "To run full validity audits (A-D):"
echo "  ${PY} -u scripts/audit_pr4_validity.py --packages-path ${PACKAGES_DIR}"
echo "=============================================================================="
