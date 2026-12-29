@echo off
rem 小慈 for the Kebbi 3: the same program with the Kebbi 3's profile, for this window only. --still keeps every motor still.
set MEDCARE_KEBBI_DEVICE=kebbi-3
rem Robot app 0.18.48 or newer: an older one cannot say who is there, before 0.18.47 it stops hearing a visitor after two minutes.
if not defined MEDCARE_ROBOT_APP if exist C:\medcareai\medcare-reachy-all set MEDCARE_ROBOT_APP=C:\medcareai\medcare-reachy-all
call "%~dp0start-kebbi.cmd" %*
