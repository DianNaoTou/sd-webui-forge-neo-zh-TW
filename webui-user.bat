@echo off
cd /d "%~dp0"

call bootstrap-python.bat
if errorlevel 1 (
    echo.
    echo Python setup failed. Forge Neo was not started.
    pause
    exit /b 1
)

:: set GIT=
set "VENV_DIR=%~dp0venv-nvidia"

set "TORCH_INDEX_URL=https://download.pytorch.org/whl/cu134"
set "TORCH_COMMAND=pip install torch==2.15.0+cu134 torchvision==0.29.2+cu134 --index-url https://download.pytorch.org/whl/cu134"
set "FORGE_ORT_CUDA13="

set COMMANDLINE_ARGS=

:: --xformers --sage --uv
:: --pin-shared-memory --cuda-malloc --cuda-stream
:: --skip-python-version-check --skip-torch-cuda-test --skip-version-check --skip-prepare-environment --skip-install

call webui.bat %*
