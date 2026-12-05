# Social Media Sentiment Analysis

A small web app that predicts the sentiment of a social media post. The project has two parts:

- **Backend:** Python, FastAPI, and a trained machine-learning model.
- **Frontend:** React and Vite, which runs in your web browser.

Follow the steps below in order. You do not need to train the model to run the app: the trained model and its metrics are included in `backend/artifacts/`.

## What you need

Install these programs before starting:

1. **Python 3.11 or newer** — [download Python](https://www.python.org/downloads/). On Windows, select **Add Python to PATH** during installation.
2. **Node.js 22 LTS or newer** — install the LTS version from [nodejs.org](https://nodejs.org/). npm is included with Node.js.
3. **A terminal** — Terminal on macOS/Linux, or PowerShell on Windows.
4. **An internet connection** for installing the app's packages.

Check that Python and Node.js are installed by opening a terminal and running:

```text
python3 --version
node --version
npm --version
```

On Windows, use `py --version` instead of `python3 --version`. If any command is not recognized, install that program using the links above, close and reopen the terminal, then try again.

## Run the app on macOS or Linux

Open a terminal **in the project folder** (the folder containing this README). Keep the backend and frontend running in two separate terminal windows.

### 1. Set up and start the Python backend

Copy and paste these commands into the first terminal, one at a time:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

The first installation can take a few minutes. Leave this terminal open. When you see that Uvicorn is running, the backend is ready at `http://localhost:8000`.

### 2. Set up and start the website

Open a **second terminal** in the project folder (the folder containing this README), then copy and paste:

```bash
cd frontend
npm install
npm run dev
```

Leave this terminal open too. Vite will display a local address, usually `http://localhost:5173`.

### 3. Open and use the app

Open `http://localhost:5173` in your browser. Enter a social media comment and select **Analyze Sentiment**. Both terminals must remain open while you use the app.

## Windows setup

Open PowerShell in the project folder. Use two PowerShell windows, one for each part.

### Backend — first PowerShell window

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

If PowerShell says script execution is disabled when activating the environment, run this once in that PowerShell window, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### Frontend — second PowerShell window

Open the second window in the project folder, then run:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Keep both PowerShell windows open while using the app.

## Optional: train the model again

This is not required for normal use. The project already includes the trained model file `backend/artifacts/sentiment_pipeline.pkl` and metrics file `backend/artifacts/metrics.json`.

To create a new model, first complete the backend setup above, stop the backend with **Ctrl+C**, and make sure the Python virtual environment is active. From the `backend` folder, run:

```bash
python train.py
```

Training downloads the dataset through KaggleHub, so it requires an internet connection and can take several minutes. When it finishes, start the backend again with `python -m uvicorn main:app --reload`.

## Useful addresses

- Website: `http://localhost:5173`
- Backend health check: `http://localhost:8000/`
- Interactive API documentation: `http://localhost:8000/docs`
- Sentiment and model metrics API: `http://localhost:8000/metrics`

## Troubleshooting

- **The page says it cannot connect to the backend:** confirm the backend terminal is still running at `http://localhost:8000`.
- **The website does not load at port 5173:** check the address printed by `npm run dev`; if port 5173 is occupied, Vite may choose another port.
- **`python3` is not recognized:** on Windows use `py` for creating the virtual environment (`py -m venv .venv`). On macOS/Linux, install Python 3 and try again.
- **`npm` or `node` is not recognized:** install Node.js LTS, close and reopen the terminal, and check the version commands in “What you need.”
- **`No such file or directory: artifacts/sentiment_pipeline.pkl`:** check that you started the backend from the `backend` folder and that `backend/artifacts/sentiment_pipeline.pkl` exists. If it is missing, use the optional training steps above.
- **You closed a terminal:** open it again in the project folder, activate the backend environment if needed (`cd backend` then `source .venv/bin/activate` on macOS/Linux, or `cd backend` then `.venv\Scripts\Activate.ps1` on Windows), and restart that part using the commands above.

To stop either running part, click its terminal and press **Ctrl+C**.