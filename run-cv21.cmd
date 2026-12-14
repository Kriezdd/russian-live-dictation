@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
if not exist "%PY%" (
    echo Missing .venv. See README.md for setup.
    goto failed
)
"%PY%" -c "import soundfile as sf,sys; sys.exit(sf.__version__!='0.14.0' or 'MP3' not in sf.available_formats())" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install --disable-pip-version-check --only-binary=:all: soundfile==0.14.0
    if errorlevel 1 goto failed
)
"%PY%" -c "import soundfile as sf,sys; sys.exit('MP3' not in sf.available_formats())"
if errorlevel 1 goto failed
"%PY%" -u -m scripts.run_cv21
if errorlevel 1 goto failed
if exist "data\microphone\phrases\results.json" (
    "%PY%" -u -m scripts.compare_acoustics cv21 D
    if errorlevel 1 goto failed
)
echo CV21 finished. Reports in data\local-audit\paired-acoustics
if /i not "%~1"=="--no-pause" pause
exit /b 0
:failed
echo CV21 stopped. See error above. Run again to resume.
if /i not "%~1"=="--no-pause" pause
exit /b 1
