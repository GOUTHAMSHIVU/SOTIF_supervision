
@echo off
setlocal

:: ===========================================================================
:: SOTIF MONITOR PIPELINE
:: Runs Stages 11 -> 12 -> 13
::
:: Python Environment:
:: D:\CondaEnvs\sotif_super
::
:: Run from C:\SOTIF_supervision
:: ===========================================================================

:: Move to project root directory
cd /d "%~dp0"

:: ---------------------------------------------------------------------------
:: CONFIGURATION
:: ---------------------------------------------------------------------------

set "PYTHON=D:\CondaEnvs\sotif_super\python.exe"

set "OUTPUT=D:\SOTIF_supervision_workspace\bdd100k_monitor"
set "LOG=%OUTPUT%\pipeline_run.log"
set "DIST=%OUTPUT%\person_distribution.npz"

:: Create output directory
if not exist "%OUTPUT%" mkdir "%OUTPUT%"

:: Initialize log
echo. > "%LOG%"

echo =========================================================== >> "%LOG%"
echo SOTIF Monitor Pipeline - Started %DATE% %TIME% >> "%LOG%"
echo =========================================================== >> "%LOG%"

echo.
echo ===========================================================
echo       SOTIF MONITOR PIPELINE
echo ===========================================================
echo.

:: ---------------------------------------------------------------------------
:: CHECK PYTHON ENVIRONMENT
:: ---------------------------------------------------------------------------

echo [PIPELINE] Checking Python environment ...

if not exist "%PYTHON%" (
    echo [ERROR] Python interpreter not found: %PYTHON%
    echo [ERROR] Python interpreter not found: %PYTHON% >> "%LOG%"
    goto environment_failed
)

echo [PIPELINE] Python: %PYTHON%
echo [PIPELINE] Python: %PYTHON% >> "%LOG%"

"%PYTHON%" --version >> "%LOG%" 2>&1

:: Check required OpenCV installation
"%PYTHON%" -c "import cv2; print('OpenCV version:', cv2.__version__)" >> "%LOG%" 2>&1

if errorlevel 1 (
    echo [ERROR] OpenCV is missing from the selected environment.
    echo [ERROR] OpenCV import failed. >> "%LOG%"
    goto environment_failed
)

echo [PIPELINE] Python environment verified.
echo [PIPELINE] Environment verified successfully. >> "%LOG%"

:: ---------------------------------------------------------------------------
:: DELETE STALE DISTRIBUTION
:: Previous GAP run used a different feature dimension.
:: Current feature layer: layer3_2x2 (4096-d)
:: ---------------------------------------------------------------------------

if exist "%DIST%" (
    echo.
    echo [PIPELINE] Deleting previous person distribution ...
    echo [PIPELINE] Deleting old distribution: %DIST% >> "%LOG%"
    del "%DIST%"
)

:: ---------------------------------------------------------------------------
:: STAGE 11 - FIT PERSON FEATURE DISTRIBUTION
:: ---------------------------------------------------------------------------

echo.
echo ===========================================================
echo [STAGE 11] Fitting person feature distribution ...
echo ===========================================================

echo [STAGE 11] Started %TIME% >> "%LOG%"

"%PYTHON%" scripts\11_fit_person_distribution.py >> "%LOG%" 2>&1

if errorlevel 1 goto stage11_failed

echo [STAGE 11] Completed %TIME% >> "%LOG%"

echo [STAGE 11] SUCCESS
echo.

:: ---------------------------------------------------------------------------
:: STAGE 12 - CALIBRATE MONITOR THRESHOLD
:: ---------------------------------------------------------------------------

echo ===========================================================
echo [STAGE 12] Calibrating monitor threshold ...
echo ===========================================================

echo [STAGE 12] Started %TIME% >> "%LOG%"

"%PYTHON%" scripts\12_calibrate_monitor.py >> "%LOG%" 2>&1

if errorlevel 1 goto stage12_failed

echo [STAGE 12] Completed %TIME% >> "%LOG%"

echo [STAGE 12] SUCCESS
echo.

:: ---------------------------------------------------------------------------
:: STAGE 13 - FULL EVALUATION
:: ROC / PR CURVES
:: ---------------------------------------------------------------------------

echo ===========================================================
echo [STAGE 13] Running full evaluation ...
echo ===========================================================

echo [STAGE 13] Started %TIME% >> "%LOG%"

"%PYTHON%" scripts\13_evaluate_monitor.py >> "%LOG%" 2>&1

if errorlevel 1 goto stage13_failed

echo [STAGE 13] Completed %TIME% >> "%LOG%"

echo [STAGE 13] SUCCESS
echo.

:: ---------------------------------------------------------------------------
:: PIPELINE COMPLETE
:: ---------------------------------------------------------------------------

echo =========================================================== >> "%LOG%"
echo PIPELINE COMPLETE - Finished %DATE% %TIME% >> "%LOG%"
echo =========================================================== >> "%LOG%"

echo.
echo ===========================================================
echo            PIPELINE COMPLETE
echo ===========================================================
echo.
echo Python environment : %PYTHON%
echo Results log        : %LOG%
echo Evaluation results : %OUTPUT%\evaluation\
echo.
pause
exit /b 0

:: ===========================================================================
:: ERROR HANDLING
:: ===========================================================================

:environment_failed

echo.
echo [ERROR] Python environment validation failed.
echo [ERROR] Pipeline aborted at %TIME% >> "%LOG%"
echo Check Python installation and dependencies.
pause
exit /b 1

:stage11_failed

echo.
echo [ERROR] STAGE 11 FAILED.
echo Check log: %LOG%
echo [ERROR] Stage 11 FAILED at %TIME% >> "%LOG%"
pause
exit /b 1

:stage12_failed

echo.
echo [ERROR] STAGE 12 FAILED.
echo Check log: %LOG%
echo [ERROR] Stage 12 FAILED at %TIME% >> "%LOG%"
pause
exit /b 1

:stage13_failed

echo.
echo [ERROR] STAGE 13 FAILED.
echo Check log: %LOG%
echo [ERROR] Stage 13 FAILED at %TIME% >> "%LOG%"
pause
exit /b 1

