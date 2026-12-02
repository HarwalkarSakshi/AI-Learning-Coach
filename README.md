# AI Learning Coach: Personalized Learning & Assessment

Adaptive quiz app: pick a subject and topic, answer questions in your own words,
and get NLP-based scoring, mistake detection and revision recommendations.

## 1. Project setup
1. Install Python 3.10+ (python.org) and VS Code (code.visualstudio.com) with the *Python* extension.
2. Open this folder in VS Code, then in the terminal:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads the `all-MiniLM-L6-v2` model (~90 MB). If it can't download, the app automatically falls back to TF-IDF similarity.

## 2. Create an account
Use **Create account** on the login screen to choose a username and password.
Passwords must contain at least 8 letters, 2 digits, and 2 special characters.
Accounts are stored in the local `users.db` SQLite database, with passwords
stored as salted hashes. Keep this database private; it is excluded from Git.
Your display name, quiz attempts, and concept mastery are stored per account in
the same database, so your progress is restored after logging in again.
Use the **Your name** box at the top of the app to change your display name.
The Progress tab includes downloads for CSV and PDF progress reports.

## 3. Search your notes in feedback
In the Quiz tab, upload a UTF-8 `.txt` file or a text-based `.pdf`. The app
splits notes into two- or three-sentence chunks and embeds them with the same
Sentence-BERT model used for the selected subject. For incorrect or partial
answers, the two closest chunks appear under **From your notes**. Scanned PDFs
without extractable text are not supported.

## 4. Generate questions from your notes
After uploading notes, choose **Generate questions from notes** to create the
selected number of questions using the local Ollama model. This does not
require an API key and keeps note text on this computer. Install Ollama from
[ollama.com/download](https://ollama.com/download), then download the default
model in PowerShell:
```powershell
ollama pull qwen2.5:3b
```
Make sure Ollama is running before generating questions. The model download
uses disk space and the first local generation may take a little while. If
Ollama or the selected model is unavailable, the app falls back to the built-in
question bank. Sentence-BERT must also be available to score note-generated
questions.

## 5. Teacher dashboard
Signed-in users can create a teacher account from the Teacher tab using a
username and password. Teacher passwords must contain at least 8 letters,
2 digits, and 2 special characters; they are stored as salted hashes in
`users.db`. Teacher signup is open to all signed-in users. The dashboard charts
the 10 concepts with the lowest average score and flags students whose average
score is below 60%. Its CSV download includes both summaries.

## 6. Quiz practice and progress
Built-in quizzes let students choose **Easy**, **Medium**, **Hard**, or **Any**
difficulty and **Short answer**, **Multiple choice**, or **Mixed** questions.
Difficulty is estimated relative to the other questions in the selected topic.
After results, students can retry questions that were not marked correct. The
Home tab recommends the three concepts with the lowest saved mastery and shows
the current study streak and progress toward a three-quiz weekly goal.

## 7. How it maps to the pipeline
| Step | Where |
|---|---|
| Dataset (topics, questions, answers, explanations) | `data/questions.json` |
| Student interface (subject/topic selection) | `app.py` |
| Question generation | `Engine.generate_questions` (bank + auto cloze), `question_generator.py` (notes) |
| Answer evaluation | `Engine.evaluate` (semantic similarity, keyword coverage and multiple choice) |
| Mistake identification | label + concept-confusion check, per-concept mastery |
| Personalized feedback | `Engine.feedback`, `Engine.recommend` |
| Student progress exports | `reports.py` (CSV and PDF) |

## 8. How scoring works
For English, `score = 0.7 × semantic similarity + 0.3 × key-term coverage`.
Hindi and Kannada use language-specific weights.
- Similarity: cosine between your answer and the reference answer embedding.
- Labels: Correct (≥70%), Partially correct (≥40%), Incorrect, Too brief.
- The quiz summary is the percentage of questions labeled **Correct**. Empty
  answers receive zero.
- Concept confusion: your answer is closer to a *different* concept's reference answer.
- Mastery per concept is an exponential moving average, so weak concepts are asked more often.

## 9. Add your own content
Edit `data/questions.json`: add subjects, topics and questions with `concept`, `answer`, `keywords`, `explanation`.

## 10. Database changes
On startup, the app creates the quiz-session table and backfills approximate
session records from older attempt timestamps so existing progress can
contribute to streaks and weekly goals.
