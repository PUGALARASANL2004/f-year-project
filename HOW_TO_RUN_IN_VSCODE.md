# How to Run This Project in VSCode (Step-by-Step Guide)

Follow these exact instructions to run the **Generative AI for Battery Performance** project completely and without errors.

> **Prerequisite**: Ensure you have Python and VSCode installed on your Windows machine.

---

### Step 1: Open the Project Correctly
1. Launch **Visual Studio Code**.
2. Go to **File > Open Folder...**
3. Select the main project folder: `Generative-AI-For-Battery-Performance-main` (the folder that contains `README.md`).

---

### Step 2: Open the Terminal
1. In the VSCode top menu, click **Terminal > New Terminal**.
2. Ensure you are using **PowerShell** or **Command Prompt** (not Git Bash, if possible, to avoid path issues).

---

### Step 3: Navigate to the Web Application Folder
All commands **MUST** be run inside the `battery_web_app` directory.
Type the following command in the terminal and press **Enter**:

```powershell
cd battery_web_app
```

---

### Step 4: Activate the Virtual Environment
This project relies on a specific Python environment (`venv_web`) to work correctly.
Run this command to activate it:

```powershell
.\venv_web\Scripts\activate
```

> **Check**: You should see `(venv_web)` appear at the very beginning of your terminal command line. If you don't see it, the environment is not active.

---

### Step 5: Install Required Libraries
To fix any missing dependencies (like the `daphne` or `django` errors), run this command:

```powershell
pip install -r requirements.txt
```

---

### Step 6: Initialize the Database
Before starting the server, ensure the database is set up correctly by running:

```powershell
python manage.py migrate
```

---

### Step 7: Run the Server
Now, start the application with this command:

```powershell
python manage.py runserver
```

> **Success**: You should see a message saying:  
> `Starting development server at http://127.0.0.1:8000/`

---

### Step 8: Open the Application
1. Open your web browser (Chrome, Edge, Firefox).
2. Type this URL in the address bar:  
   **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

---

### 🛑 Troubleshooting Common Errors

**Error: "ModuleNotFoundError: No module named..."**
- **Fix**: You likely skipped **Step 5**. Run `pip install -r requirements.txt` again.

**Error: "Port is already in use"**
- **Fix**: Another instance of the server is running.
  1. Click inside the terminal and press `Ctrl + C` to stop it.
  2. Or, run on a different port: `python manage.py runserver 8080`

**Error: "python is not recognized..."**
- **Fix**: Make sure you have installed Python and added it to your system PATH. If you activated the environment in Step 4, this shouldn't happen.
