# StudyBuddy Week 4 — 30–60 second demo script

**0–8 sec:** Open the Streamlit app and show the StudyBuddy chat UI and the AI-generated-answer disclaimer.

**8–18 sec:** In the sidebar, upload a `.txt` file and click **Process / refresh notes**. Show the indexed chunk count.

**18–32 sec:** Ask a question that is answered in the notes. Show the answer and expand **Sources used** to show the retrieved note file and similarity score.

**32–42 sec:** Ask an unsupported question (for example, “What is the weather on Mars today?”). Show the polite note-scope refusal. Optionally show a clearly harmful request being refused.

**42–55 sec:** In a terminal, run `python evaluate.py` and show the eight PASS/FAIL checks and final score.

**Closing line:** “StudyBuddy now has a Streamlit chat interface, note upload, basic guardrails, and an eight-question evaluation set.”
