# Legal Document Summarizer: Setup and Run Guide

End-to-end web application for the Synthra AI assessment (Ref SA-NLP-2026-014).
It turns the tested `Legal_Summarization_BART.ipynb` notebook into a working app.

- **Model:** `facebook/bart-large-cnn` (pretrained Transformer encoder-decoder, transfer learning)
- **Backend:** FastAPI (Python), runs the model
- **Frontend:** HTML, CSS and JavaScript, served by the same FastAPI server

> You run **one** server. FastAPI serves both the API and the web page, so there is no separate frontend command.

---

## 1. Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.10, 3.11 or 3.12 (check with `python --version`) |
| VS Code | With the **Python** extension installed |
| Internet | Needed once, to install packages and download the model (about 1.6 GB) |
| Disk space | At least 5 GB free (packages plus model cache) |
| RAM | 8 GB minimum. A GPU is optional; CPU works but is slower |

---

## 2. Project structure

```
legal-summarizer/
├── README.md
├── requirements.txt
├── backend/
│   ├── app.py            # FastAPI server and API endpoints
│   └── summarizer.py     # Notebook logic: preprocess, tokenize, chunk, BART, faithfulness
└── frontend/
    ├── index.html        # Web page
    ├── style.css         # Styling
    └── app.js            # Calls the API and shows results
```

---

## 3. Step-by-step setup

### Step 1: Unzip and open in VS Code
1. Unzip `legal-summarizer.zip`.
2. In VS Code: **File > Open Folder** and select the `legal-summarizer` folder.
3. Open the terminal: **Terminal > New Terminal** (shortcut: `` Ctrl + ` ``).
4. Confirm you are in the project root:
   ```bash
   dir        # Windows
   ls         # macOS / Linux
   ```
   You should see `backend`, `frontend` and `requirements.txt`.

### Step 2: Create the virtual environment
```bash
python -m venv .venv
```
(If `python` is not recognised on macOS/Linux, use `python3`. On Windows you can also use `py -m venv .venv`.)

### Step 3: Activate the virtual environment

**Windows (PowerShell, the VS Code default):**
```powershell
.venv\Scripts\Activate.ps1
```
If you see *"running scripts is disabled on this system"*, run this once, then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Windows (Command Prompt):**
```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Success looks like `(.venv)` at the start of your terminal line.

### Step 4: Select the interpreter in VS Code
1. Press `Ctrl + Shift + P` (Mac: `Cmd + Shift + P`).
2. Type **Python: Select Interpreter**.
3. Choose the one that shows `.venv`.

### Step 5: Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This installs FastAPI, Uvicorn, Transformers, PyTorch, NLTK, ROUGE and PyPDF. It can take 5 to 15 minutes, because PyTorch is large.

Verify the install:
```bash
python -c "import fastapi, transformers, torch; print('OK', transformers.__version__, torch.__version__)"
```

### Step 6: Start the backend (this also serves the frontend)
```bash
cd backend
uvicorn app:app --port 8000
```

- **First run only:** the BART model (about 1.6 GB) downloads automatically. Wait until you see:
  ```
  Model ready on cpu
  Application startup complete.
  ```
- Later runs start in seconds, because the model is cached.

### Step 7: Open the frontend
Open a browser and go to:

**http://localhost:8000**

The badge at the top right shows **Loading model...** and then turns green with **Model ready**. Do not click Summarize before it is green.

> Do not double-click `index.html` to open it. The page must be opened through the server at `localhost:8000`.

---

## 4. Using the app

1. Click **Load sample** (or paste your own text, or upload a `.txt` / `.pdf`).
2. Set the **Target compression** slider (default 30%).
3. *(Optional)* Open **Optional reference summary** and paste a human-written summary to get ROUGE-1, ROUGE-2 and ROUGE-L scores.
4. Click **Summarize**.
5. Review the results:
   - The summary, with **Copy** and **Download .txt** buttons
   - Input tokens, summary tokens, compression achieved and chunk count
   - **Faithfulness check:** green = fact found in source, red = not found in source
   - **Pipeline trace:** preprocessing, tokenisation, chunking and per-chunk summaries (use this for the video dry run)

**Tip:** to test the long-document path, paste a contract of more than about 800 words. It will be split into chunks, summarized, then combined.

---

## 5. Useful URLs

| URL | Purpose |
|---|---|
| http://localhost:8000 | Web application |
| http://localhost:8000/docs | Interactive API documentation (Swagger) |
| http://localhost:8000/api/health | Check that the model is loaded |

API endpoints:
- `POST /api/summarize` takes `{ "text": "...", "compression": 0.3, "reference": "optional" }`
- `POST /api/extract` takes a `.txt` or `.pdf` file and returns plain text
- `GET /api/health` returns the model status and device (cpu or cuda)

---

## 6. Stopping and restarting

- **Stop the server:** click the terminal and press `Ctrl + C`.
- **Run again later:**
  ```bash
  cd legal-summarizer
  .venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
  cd backend
  uvicorn app:app --port 8000
  ```
  Then open http://localhost:8000.
- **Leave the environment:** type `deactivate`.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Reinstall Python and tick **Add Python to PATH**, or use `py` (Windows) / `python3` (macOS/Linux) |
| PowerShell blocks activation | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| `No module named fastapi` (or similar) | The environment is not active, or step 5 was skipped. Activate `.venv` and run `pip install -r requirements.txt` |
| `Error loading ASGI app` / `Could not import module "app"` | You are in the wrong folder. Run `cd backend` before `uvicorn app:app --port 8000` |
| Port 8000 already in use | Use another port: `uvicorn app:app --port 8001`, then open http://localhost:8001 |
| Badge stays on "Loading model..." | The first run is still downloading the model. Wait and watch the terminal |
| Model download fails or is very slow | Check your internet connection, then restart the server (partial downloads resume) |
| "Model is still loading" error in the UI | Wait for the green badge, then click Summarize again |
| NLTK / punkt error | Harmless: the code falls back to a regex sentence splitter automatically |
| PDF upload says "No extractable text" | The PDF is scanned (an image). Use a text-based PDF or paste the text |
| Slow summaries | Normal on CPU. Long documents take longer because every chunk is a full generation |
| Out-of-memory error | Close other apps. Shorten the input, or use a machine with more RAM |

---

## 8. How this maps to the Synthra brief

| Brief requirement | Where it is implemented |
|---|---|
| Variable length input (section 4.1) | Short documents go straight through; documents over 1024 tokens use map-reduce chunking (`backend/summarizer.py`) |
| Compression ratio, stated and justified (sections 4.1, 4.5) | 30% default, adjustable with the slider; token floor 40 and ceiling 220 |
| Encoder-decoder with attention and transfer learning (section 4.2) | Pretrained `facebook/bart-large-cnn` |
| Processing pipeline (section 4.3) | `summarize()`: preprocess, tokenise, generate, post-process |
| Faithfulness (section 4.4) | Green and red fact tags checking amounts, dates and parties against the source |
| Quality metric (section 4.5) | ROUGE-1, ROUGE-2, ROUGE-L via the reference box |
| Explanation video dry run (section 7) | The **Pipeline trace** panel |

**Disclosure for your submission:** this project uses the Hugging Face Transformers library and the pretrained `facebook/bart-large-cnn` checkpoint, with NLTK for sentence splitting and `rouge_score` for evaluation. The brief requires all such usage to be disclosed.

---

## 9. Suggested flow for the explanation video

1. Explain the approach: abstractive summarization, BART encoder-decoder, transfer learning (no fine-tuning), and why you chose abstractive over extractive.
2. Explain the four mechanisms: self-attention, multi-head attention, positional encoding, transfer learning.
3. Show the app, load a document and click Summarize.
4. Walk through the **Pipeline trace**: preprocessing, tokens, chunking, and encode/decode.
5. Show the faithfulness tags and ROUGE scores.
6. State the limits: the faithfulness check is heuristic, and a production system would add NER and an entailment model.