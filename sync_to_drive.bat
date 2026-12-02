@echo off
echo Syncing SOTIF_supervision to Drive...
robocopy "C:\SOTIF_supervision" "D:\SOTIF_supervision_workspace\code\SOTIF_supervision" /MIR /XD .git __pycache__ .ipynb_checkpoints "C:\SOTIF_supervision\data" /XF *.pyc /NFL /NDL
echo Done.