# COMP 3105A — Assignment 1

## Details
Students Invovled:
* Janani Ramadass ____ (101295791)
* Eric Chu ______________ (101305992)

Due Date: October 4, 2026 11:59 PM

## Submitted Files
These files have been submitted individually on Brightspace:
1. A1codes.py
2. requirements.txt
3. A1report.pdf
4. README.md

## Installation Instructions for Windows
The assignment states that grading uses Python 3.10.

1. Check installed Python versions
Open PowerShell and run:

    py -0p

Look for Python 3.10. If it is not listed, install a Python 3.10 Windows version, reopen PowerShell, and run the command again.

2. Go to the assignment directory

    cd C:~\COMP3105_A1

3. Create a local virtual environment using Python 3.10

    py -3.10 -m venv .venv

If a previous .venv is broken and you need to rebuild it:

    Remove-Item -Recurse -Force .venv
    py -3.10 -m venv .venv

4. Activate the environment

    .\.venv\Scripts\Activate.ps1

The prompt should begin with something like:

    (.venv) PS C:~\COMP3105_A1>

To deactivate the the environment, type in the following command:

    deactivate

If PowerShell blocks activation, use this only for the current terminal session:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1

5. Confirm the active interpreter

    python --version
    python -c "import sys; print(sys.executable)"

Expected:
- Python 3.10.x
- A path ending in A1\.venv\Scripts\python.exe

PACKAGE INSTALLATION
Upgrade pip first:

    python -m pip install --upgrade pip

Install core packages:

    pip install -r requirements.txt

## Running the code
To run the assignment type into your vitural environment:

    python script.py

