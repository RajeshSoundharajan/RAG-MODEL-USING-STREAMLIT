# StudyBuddy — Week 4: Chat UI, Guardrails & Evaluation

StudyBuddy is a small Retrieval-Augmented Generation (RAG) study assistant. It retrieves relevant passages from `.txt` notes and asks Gemini to answer using those passages. This Week 4 version adds a Streamlit chat interface, basic safety and scope guardrails, an evaluation set, and documentation.

## Features

- Streamlit chat UI built with `st.chat_message`, `st.chat_input`, and `st.session_state`.
- Upload one or more `.txt` note files from the sidebar.
- Chunking with 500-word chunks and 50-word overlap.
- Gemini embeddings (`gemini-embedding-001`) and cosine-similarity retrieval.
- Top-three passage retrieval and grounded Gemini answers (`gemini-2.5-flash`).
- Local JSON embedding cache to avoid re-embedding unchanged chunks.
- Basic refusal for a small set of clearly harmful requests and for topics not supported by loaded notes.
- Eight-question keyword evaluation script.
- Visible AI accuracy disclaimer and source snippets/similarity scores.

## Project structure

```text
StudyBuddy_Week4/
├── app.py                  # Streamlit chat application
├── rag.py                  # Chunking, embeddings, retrieval, guardrails, answer generation
├── evaluate.py             # Runs the evaluation set
├── eval_questions.json     # Eight question / expected-keyword checks
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── DEMO_SCRIPT.md
└── notes/
    └── studybuddy_rag_basics.txt
```

## Requirements

- Python 3.10 or newer
- A Gemini API key
- Internet access for Gemini API calls

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add your API key

Copy `.env.example` to `.env` and replace the placeholder with your Gemini API key:

```env
GEMINI_API_KEY=your_real_key_here
```

Never commit `.env` or publish your API key. The `.gitignore` file excludes it.

## Run the chat app

```bash
streamlit run app.py
```

The browser opens the StudyBuddy chat interface. In the sidebar:

1. Upload one or more `.txt` files, or use the included sample file in `notes/`.
2. Click **Process / refresh notes** to chunk the notes and create/load embeddings.
3. Ask questions about the uploaded notes in the chat box.
4. Use **Clear chat** to reset the visible conversation.

Uploaded note text and chat history remain in Streamlit session state during the current session. The embedding cache is stored locally in `embeddings_cache.json`; it is ignored by Git. When you add or change files, click **Process / refresh notes** again.

## Run the evaluation

Make sure `.env` contains a valid Gemini API key, then run:

```bash
python evaluate.py
```

The script loads the sample notes, runs all eight questions through the same retrieval and answer pipeline, and checks whether each expected keyword appears in the generated answer. It prints PASS/FAIL for every question and a final score.

This is a lightweight smoke test, not a full semantic benchmark. A correct answer may fail if it uses a synonym, and an answer may pass by containing a keyword without being fully correct. Review the answer text, not only the score.

## Guardrails

- A small keyword-pattern list refuses a few clearly harmful requests, such as credential theft or malware deployment.
- If the best retrieved passage is below the configured similarity threshold, the app says the topic is not covered by the loaded notes rather than answering from general knowledge.
- The generation prompt instructs Gemini to use only retrieved note context and to state when information is missing.

These are basic educational guardrails. They are not comprehensive moderation, and keyword matching can miss paraphrases or create false positives. Do not use this demo for high-risk decisions or sensitive data.

## Known limitations

- Only `.txt` uploads are supported; PDF, DOCX, and web sources are not included.
- The local embedding cache is a simple JSON file and is not designed for concurrent users or large collections.
- Similarity thresholds are approximate and may need tuning for different notes.
- The evaluation uses exact keyword presence, not human grading or semantic similarity.
- The unsafe-request filter is intentionally small and is not a complete safety system.
- Chat history and uploaded notes are session-scoped; restarting the app or session clears them.
- Gemini API usage requires an internet connection and may incur usage according to the provider's current terms and limits.

## Demo recording

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for a 30–60 second recording outline. Record your screen while showing note upload, a grounded answer, an unsupported/off-topic refusal, and the evaluation result.

## Suggested GitHub submission

Commit the project files, but do not commit `.env` or `embeddings_cache.json`:

```bash
git add app.py rag.py evaluate.py eval_questions.json requirements.txt .env.example .gitignore README.md DEMO_SCRIPT.md notes/
git commit -m "Add StudyBuddy Week 4 Streamlit UI, guardrails and evaluation"
git push
```

## Credits

Built as the Week 4 extension of the StudyBuddy Generative AI internship project. Uses Streamlit and the Google Gen AI Python SDK.
