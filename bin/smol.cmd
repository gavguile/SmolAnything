@echo off
rem Entry point of the plugin's command-line tool for cmd.exe and PowerShell on Windows.
rem Git Bash (the Bash tool of Claude Code on Windows) uses bin/smol instead.
uv run --quiet --locked --no-dev --project "%~dp0.." python -m smolanything %*
exit /b %ERRORLEVEL%
