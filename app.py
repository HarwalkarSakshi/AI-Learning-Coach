import hashlib
import hmac
import io
import random
import re
import secrets
import sqlite3
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError

import db as progress_db
from nlp_engine import (
    Engine,
    load_data,
    load_languages,
    quiz_accuracy,
    weakest_concepts,
)
from question_generator import (
    DEFAULT_OLLAMA_MODEL,
    InvalidQuestionOutput,
    OllamaAPIError,
    generate_question_from_chunk_ollama,
    select_note_chunks,
)
from reports import build_progress_csv, build_progress_pdf
from transliterate import to_script

st.set_page_config(page_title="AI Learning Coach", page_icon="🎓", layout="centered")

ss = st.session_state
ss.setdefault("authenticated", False)
USER_DB = Path(__file__).with_name("users.db")
PASSWORD_HASH_ITERATIONS = 600_000
WEEKLY_QUIZ_GOAL = 3
MCQ_PLACEHOLDER = "__choose_answer__"


def initialize_user_database():
    with sqlite3.connect(USER_DB) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                   username_key TEXT PRIMARY KEY,
                   username TEXT NOT NULL,
                   salt BLOB NOT NULL,
                   password_hash BLOB NOT NULL
               )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS teachers (
                   username_key TEXT PRIMARY KEY,
                   username TEXT NOT NULL,
                   salt BLOB NOT NULL,
                   password_hash BLOB NOT NULL
               )"""
        )


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS
    )


def password_requirements(password):
    return {
        "at least 8 letters": sum(char.isalpha() for char in password) >= 8,
        "at least 2 digits": sum(char.isdigit() for char in password) >= 2,
        "at least 2 special characters": sum(
            not char.isalnum() and not char.isspace() for char in password
        ) >= 2,
    }


def create_user(username, password):
    salt = secrets.token_bytes(16)
    try:
        with sqlite3.connect(USER_DB) as conn:
            conn.execute(
                "INSERT INTO users (username_key, username, salt, password_hash) "
                "VALUES (?, ?, ?, ?)",
                (username.casefold(), username, salt, hash_password(password, salt)),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def authenticate_user(username, password):
    with sqlite3.connect(USER_DB) as conn:
        row = conn.execute(
            "SELECT username, salt, password_hash FROM users WHERE username_key = ?",
            (username.strip().casefold(),),
        ).fetchone()
    if row is None:
        return None

    saved_username, salt, saved_hash = row
    if hmac.compare_digest(hash_password(password, salt), saved_hash):
        return saved_username
    return None


def create_teacher_account(username, password):
    salt = secrets.token_bytes(16)
    try:
        with sqlite3.connect(USER_DB) as conn:
            conn.execute(
                "INSERT INTO teachers (username_key, username, salt, password_hash) "
                "VALUES (?, ?, ?, ?)",
                (username.casefold(), username, salt, hash_password(password, salt)),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def authenticate_teacher(username, password):
    with sqlite3.connect(USER_DB) as conn:
        row = conn.execute(
            "SELECT username, salt, password_hash FROM teachers WHERE username_key = ?",
            (username.strip().casefold(),),
        ).fetchone()
    if row is None:
        return None

    saved_username, salt, saved_hash = row
    if hmac.compare_digest(hash_password(password, salt), saved_hash):
        return saved_username
    return None


def start_user_session(username):
    ss.authenticated = True
    ss.username = username
    ss.teacher_authenticated = False
    ss.pop("teacher_username", None)
    ss.pop("student_notes", None)
    ss.notes_cache_key = None
    ss.notes_chunks = []
    ss.notes_embeddings = None
    ss.notes_embedder_group = None
    ss.notes_error = None
    ss.generated_question_refs = {}
    ss.student_id, ss.student_name = progress_db.get_or_create_student(username, username)
    ss.mastery = progress_db.load_mastery(ss.student_id)
    ss.quiz = None
    ss.results = None
    ss.round = ss.get("round", 0) + 1
    ss.seen = set()


def extract_note_text(uploaded_file):
    content = uploaded_file.getvalue()
    if Path(uploaded_file.name).suffix.lower() == ".txt":
        try:
            return content.decode("utf-8-sig"), None
        except UnicodeDecodeError:
            return None, "Text notes must be encoded as UTF-8."

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            return None, "Password-protected PDFs are not supported."
        text = " ".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError:
        return None, "This PDF could not be read. Try a valid, text-based PDF."
    return text, None


def split_notes_into_chunks(text):
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]
    if len(sentences) == 1:
        return sentences

    chunks = []
    for index in range(0, len(sentences), 2):
        group = sentences[index:index + 2]
        if len(group) == 1 and chunks:
            chunks[-1] += " " + group[0]
        else:
            chunks.append(" ".join(group))
    return chunks


def update_note_embeddings(uploaded_file, subject):
    content = uploaded_file.getvalue()
    cache_key = (
        hashlib.sha256(content).hexdigest(),
        Path(uploaded_file.name).suffix.lower(),
        eng.group(subject),
        subject,
    )
    if ss.get("notes_cache_key") == cache_key:
        return

    ss.notes_cache_key = None
    ss.notes_chunks = []
    ss.notes_embeddings = None
    ss.notes_embedder_group = None
    ss.notes_error = None

    text, error = extract_note_text(uploaded_file)
    if error:
        ss.notes_cache_key = cache_key
        ss.notes_error = error
        return

    chunks = split_notes_into_chunks(text)
    if not chunks:
        ss.notes_cache_key = cache_key
        ss.notes_error = "No readable text was found in that file."
        return

    ss.notes_chunks = chunks
    with st.spinner("Embedding your notes…"):
        embedder = eng.embedder(subject)
        if embedder.kind != "sbert":
            ss.notes_chunks = []
            ss.notes_error = (
                "Notes search needs Sentence-BERT, but this subject is using the "
                "TF-IDF fallback."
            )
            ss.notes_cache_key = cache_key
            return
        ss.notes_embeddings = embedder.encode(chunks)
    subject_checker = getattr(eng, "mismatched_note_subject", None)
    if not callable(subject_checker):
        ss.notes_chunks = []
        ss.notes_embeddings = None
        ss.notes_embedder_group = None
        ss.notes_error = (
            "Subject validation is not loaded in this app instance. Restart Streamlit "
            "and upload the notes again."
        )
        ss.notes_cache_key = cache_key
        return

    mismatch = subject_checker(ss.notes_embeddings, subject)
    if mismatch:
        ss.notes_chunks = []
        ss.notes_embeddings = None
        ss.notes_embedder_group = None
        ss.notes_error = (
            f"These notes appear to be for {mismatch}, not {subject}. "
            f"Select {mismatch} or upload notes for {subject}."
        )
        ss.notes_cache_key = cache_key
        return
    ss.notes_embedder_group = eng.group(subject)
    ss.notes_cache_key = cache_key


def find_relevant_note_chunks(question, missing_terms, subject):
    chunks = ss.get("notes_chunks", [])
    embeddings = ss.get("notes_embeddings")
    if not chunks or embeddings is None:
        return []

    embedder = eng.embedder(subject)
    if embedder.kind != "sbert" or ss.get("notes_embedder_group") != eng.group(subject):
        return []

    query = question
    if missing_terms:
        query += "\nMissing key terms: " + ", ".join(missing_terms)
    query_embedding = np.asarray(embedder.encode([query])[0])
    chunk_embeddings = np.asarray(embeddings)
    denominator = np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_embedding)
    similarities = np.divide(
        chunk_embeddings @ query_embedding,
        denominator,
        out=np.zeros(len(chunks)),
        where=denominator != 0,
    )
    closest = np.argsort(similarities)[::-1][:2]
    return [chunks[index] for index in closest]


def start_bank_quiz(
    subject,
    topic,
    question_count,
    difficulty="Any",
    question_type="Short answer",
):
    with st.spinner("Loading language model…"):
        eng.prepare(subject)
    ss.quiz = eng.generate_questions(
        subject,
        topic,
        question_count,
        ss.mastery,
        ss.seen,
        difficulty=difficulty,
        question_type=question_type,
    )
    if len(ss.quiz) < question_count:
        st.warning(
            f"Only {len(ss.quiz)} questions are available for this topic and difficulty."
        )
    ss.generated_question_refs = {}
    ss.seen.update(question["id"] for question in ss.quiz)
    ss.results = None
    ss.round += 1


def prepare_generated_question_refs(questions, subject):
    eng.prepare(subject)
    embedder = eng.embedder(subject)
    reference_texts = []
    for question in questions:
        reference_texts.extend(
            (question["answer"], question["answer"] + " " + question["explanation"])
        )
    vectors = embedder.encode(reference_texts)
    return {
        question["id"]: vectors[index * 2:index * 2 + 2]
        for index, question in enumerate(questions)
    }


def generate_quiz_from_notes(
    subject, topic, question_count, difficulty="Any", question_type="Short answer"
):
    if eng.embedder(subject).kind != "sbert":
        st.warning(
            "Note-generated questions need Sentence-BERT for scoring. Starting a quiz "
            "from the built-in question bank instead."
        )
        start_bank_quiz(subject, topic, question_count, difficulty, question_type)
        return

    ss.quiz = None
    ss.results = None
    ss.generated_question_refs = {}
    language_names = {"en": "English", "hi": "Hindi", "kn": "Kannada"}
    generated = []
    rejected = 0
    api_error = None
    progress = st.progress(0.0)
    try:
        chunks = select_note_chunks(ss.notes_chunks, question_count)
        for index, chunk in enumerate(chunks):
            try:
                with st.spinner(
                    f"Generating question {index + 1} of {question_count}…"
                ):
                    payload = generate_question_from_chunk_ollama(
                        chunk,
                        subject,
                        topic,
                        language_names[eng.lang(subject)],
                        DEFAULT_OLLAMA_MODEL,
                        avoid_questions=[
                            question["question"] for question in generated
                        ],
                        difficulty=difficulty,
                    )
            except InvalidQuestionOutput:
                rejected += 1
            except OllamaAPIError as error:
                api_error = str(error)
                break
            else:
                generated.append(
                    {
                        **payload,
                        "id": f"notes-{uuid4().hex}",
                        "subject": subject,
                        "topic": topic,
                        "concept": f"Notes: {payload['keywords'][0]}",
                        "type": "notes_generated",
                    }
                )
            progress.progress((index + 1) / question_count)
    finally:
        progress.empty()

    if api_error:
        st.warning(f"{api_error} Starting a quiz from the built-in question bank.")
        start_bank_quiz(subject, topic, question_count, difficulty, question_type)
        return
    if len(generated) != question_count:
        st.warning(
            f"Generated {len(generated)} of {question_count} valid questions"
            f" ({rejected} invalid response(s)). Starting a quiz from the built-in "
            "question bank to match your selection."
        )
        start_bank_quiz(subject, topic, question_count, difficulty, question_type)
        return

    topic_questions = [*eng.data[subject][topic], *generated]
    if question_type == "Multiple choice":
        generated = [
            eng.make_multiple_choice(
                question, topic_questions, random.Random(ss.round + index)
            )
            for index, question in enumerate(generated)
        ]
    elif question_type == "Mixed":
        generated = [
            eng.make_multiple_choice(
                question, topic_questions, random.Random(ss.round + index)
            )
            if index % 2
            else question
            for index, question in enumerate(generated)
        ]
    for question in generated:
        question["difficulty"] = difficulty if difficulty != "Any" else None

    with st.spinner("Preparing generated questions for scoring…"):
        ss.generated_question_refs = prepare_generated_question_refs(generated, subject)
    ss.quiz = generated
    ss.seen.update(question["id"] for question in generated)
    ss.results = None
    ss.round += 1
    st.success(f"Generated {len(generated)} question(s) from your notes.")


def backfill_old_attempt_concepts():
    question_concepts = {}
    for question in eng.all_q:
        concept = "|".join(
            (question["subject"], question["topic"], question["concept"])
        )
        variants = [question] + Engine.cloze_options(question)
        for variant in variants:
            question_concepts.setdefault(variant["question"], concept)
    progress_db.backfill_missing_concepts(question_concepts)


def show_teacher_dashboard():
    st.subheader("Teacher dashboard")
    if not ss.get("teacher_authenticated", False):
        st.info(
            "Teacher signup is open to all signed-in users. Anyone with a student "
            "account can create a teacher account."
        )
        login_tab, signup_tab = st.tabs(["Teacher login", "Create teacher account"])

        with login_tab:
            with st.form("teacher_login"):
                teacher_login_username = st.text_input(
                    "Teacher username", key="teacher_login_username"
                )
                teacher_login_password = st.text_input(
                    "Teacher password", type="password", key="teacher_login_password"
                )
                login_submitted = st.form_submit_button("Log in to teacher dashboard")

            if login_submitted:
                username = authenticate_teacher(
                    teacher_login_username, teacher_login_password
                )
                if username:
                    ss.teacher_authenticated = True
                    ss.teacher_username = username
                    st.rerun()
                st.error("Incorrect teacher username or password.")

        with signup_tab:
            st.caption(
                "Password must contain at least 8 letters, 2 digits, and 2 special "
                "characters."
            )
            with st.form("create_teacher_account"):
                teacher_username = st.text_input(
                    "Choose a teacher username", key="teacher_signup_username"
                )
                teacher_password = st.text_input(
                    "Choose a teacher password",
                    type="password",
                    key="teacher_signup_password",
                )
                teacher_password_confirm = st.text_input(
                    "Confirm teacher password",
                    type="password",
                    key="teacher_signup_password_confirm",
                )
                signup_submitted = st.form_submit_button("Create teacher account")

            if signup_submitted:
                username = teacher_username.strip()
                missing = [
                    requirement
                    for requirement, passed in password_requirements(
                        teacher_password
                    ).items()
                    if not passed
                ]
                if not username:
                    st.error("Enter a teacher username.")
                elif len(username) > 64:
                    st.error("Teacher username must be 64 characters or fewer.")
                elif missing:
                    st.error("Password needs " + ", ".join(missing) + ".")
                elif teacher_password != teacher_password_confirm:
                    st.error("The passwords do not match.")
                elif not create_teacher_account(username, teacher_password):
                    st.error("That teacher username already exists. Choose another.")
                else:
                    ss.teacher_authenticated = True
                    ss.teacher_username = username
                    st.rerun()
        return

    if not ss.get("legacy_concepts_backfilled", False):
        backfill_old_attempt_concepts()
        ss.legacy_concepts_backfilled = True

    if st.button("Log out from teacher dashboard"):
        ss.teacher_authenticated = False
        ss.pop("teacher_username", None)
        st.rerun()

    weak_concepts = progress_db.get_weakest_concepts()
    students_needing_help = progress_db.get_students_needing_help()

    st.subheader("Weakest concepts")
    if weak_concepts:
        concepts_df = pd.DataFrame(
            weak_concepts,
            columns=["Concept", "Average score", "Attempts"],
        )
        concepts_df["Concept"] = concepts_df["Concept"].str.replace(
            "|", " · ", regex=False
        )
        concepts_df["Average score (%)"] = (concepts_df.pop("Average score") * 100).round(1)
        st.bar_chart(concepts_df.set_index("Concept")["Average score (%)"])
        concepts_df["Average score (%)"] = concepts_df["Average score (%)"].map(
            lambda score: f"{score:.1f}%"
        )
        st.dataframe(concepts_df, hide_index=True, use_container_width=True)
    else:
        st.info("No quiz attempts with concept data yet.")

    st.subheader("Students who may need help")
    st.caption("Students are listed when their average score across attempts is below 60%.")
    if students_needing_help:
        students_df = pd.DataFrame(
            students_needing_help,
            columns=["Name", "Username", "Average score", "Attempts"],
        )
        students_df["Average score"] = students_df["Average score"].map(
            lambda score: f"{score:.1%}"
        )
        st.dataframe(students_df, hide_index=True, use_container_width=True)
    else:
        st.success("No students are currently below the 60% threshold.")

    report_rows = [
        {
            "Type": "Weak concept",
            "Student name": "",
            "Username": "",
            "Concept": concept.replace("|", " · "),
            "Average score (%)": round(average_score * 100, 1),
            "Attempts": attempt_count,
        }
        for concept, average_score, attempt_count in weak_concepts
    ]
    report_rows.extend(
        {
            "Type": "Student needing help",
            "Student name": name,
            "Username": username,
            "Concept": "",
            "Average score (%)": round(average_score * 100, 1),
            "Attempts": attempt_count,
        }
        for name, username, average_score, attempt_count in students_needing_help
    )
    report_df = pd.DataFrame(
        report_rows,
        columns=[
            "Type",
            "Student name",
            "Username",
            "Concept",
            "Average score (%)",
            "Attempts",
        ],
    )
    st.download_button(
        "Download teacher report (CSV)",
        data=report_df.to_csv(index=False),
        file_name="teacher-report.csv",
        mime="text/csv",
    )


def show_login():
    st.title("🎓 AI Learning Coach")
    st.subheader("Log in or create an account")
    login_tab, signup_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("login"):
            login_username = st.text_input("Username", key="login_username")
            login_password = st.text_input("Password", type="password", key="login_password")
            login_submitted = st.form_submit_button("Log in", type="primary")

        if login_submitted:
            username = authenticate_user(login_username, login_password)
            if username:
                start_user_session(username)
                st.rerun()
            st.error("Incorrect username or password.")

    with signup_tab:
        st.caption("Password must contain at least 8 letters, 2 digits, and 2 special characters.")
        with st.form("create_account"):
            new_username = st.text_input("Choose a username", key="new_username")
            new_password = st.text_input("Choose a password", type="password", key="new_password")
            confirm_password = st.text_input(
                "Confirm password", type="password", key="confirm_password"
            )
            signup_submitted = st.form_submit_button("Create account", type="primary")

        if signup_submitted:
            username = new_username.strip()
            requirements = password_requirements(new_password)
            missing = [requirement for requirement, passed in requirements.items() if not passed]
            if not username:
                st.error("Enter a username.")
            elif len(username) > 64:
                st.error("Username must be 64 characters or fewer.")
            elif missing:
                st.error("Password needs " + ", ".join(missing) + ".")
            elif new_password != confirm_password:
                st.error("The passwords do not match.")
            elif not create_user(username, new_password):
                st.error("That username already exists. Choose another.")
            else:
                start_user_session(username)
                st.rerun()


initialize_user_database()
progress_db.initialize_database()
if ss.authenticated:
    for key in ("login_password", "new_password", "confirm_password"):
        ss.pop(key, None)
    if ss.get("teacher_authenticated"):
        for key in (
            "teacher_login_password",
            "teacher_signup_password",
            "teacher_signup_password_confirm",
        ):
            ss.pop(key, None)
    if "student_id" not in ss:
        ss.student_id, ss.student_name = progress_db.get_or_create_student(
            ss.username, ss.username
        )
        ss.mastery = progress_db.load_mastery(ss.student_id)

if not ss.authenticated:
    show_login()
    st.stop()


@st.cache_resource(show_spinner="Loading NLP model…")
def get_engine():
    return Engine(load_data(), load_languages())


eng = get_engine()
ss.setdefault("quiz", None)
ss.setdefault("generated_question_refs", {})
ss.setdefault("results", None)
ss.setdefault("round", 0)
ss.setdefault("seen", set())
study_stats = progress_db.get_study_stats(ss.student_id)


def convert_box(key, lang):
    """Runs when you click outside an answer box or press Ctrl+Enter:
    English letters are converted to Hindi/Kannada script."""
    ss[key] = to_script(ss[key], lang)


st.title(f"Welcome, {ss.student_name}!")
st.write("Your personalized learning space is ready. Choose a subject and take a quiz, "
         "or review your progress.")
if st.button("Log out"):
    ss.authenticated = False
    ss.teacher_authenticated = False
    ss.pop("username", None)
    ss.pop("teacher_username", None)
    ss.pop("student_id", None)
    ss.pop("student_name", None)
    for key in (
        "teacher_login_password",
        "teacher_signup_password",
        "teacher_signup_password_confirm",
    ):
        ss.pop(key, None)
    ss.pop("student_notes", None)
    ss.notes_cache_key = None
    ss.notes_chunks = []
    ss.notes_embeddings = None
    ss.notes_embedder_group = None
    ss.notes_error = None
    ss.mastery = {}
    ss.quiz = None
    ss.generated_question_refs = {}
    ss.results = None
    ss.round += 1
    ss.seen = set()
    st.rerun()

tab_home, tab_quiz, tab_prog, tab_teacher = st.tabs(
    ["Home", "Quiz", "Progress", "Teacher"]
)

ICON = {"Correct": "✅", "Partially correct": "🟡", "Concept confusion": "🔀",
        "Too brief": "✏️", "Incorrect": "❌"}

with tab_home:
    st.subheader("Learn at your own pace")
    st.write("Take adaptive quizzes, get feedback on your answers, and focus your revision "
             "on concepts that need more practice.")
    streak_col, goal_col = st.columns(2)
    streak_col.metric("Study streak", f"{study_stats['streak_days']} days")
    goal_col.metric(
        "Weekly quiz goal",
        f"{study_stats['quizzes_this_week']} / {WEEKLY_QUIZ_GOAL}",
    )
    st.progress(
        min(study_stats["quizzes_this_week"] / WEEKLY_QUIZ_GOAL, 1.0)
    )
    st.caption(f"Complete {WEEKLY_QUIZ_GOAL} quizzes this week to meet your goal.")

    st.subheader("Your study plan")
    study_plan = weakest_concepts(ss.mastery)
    if study_plan:
        for concept_key_value, mastery_value in study_plan:
            subject_name, topic_name, concept_name = concept_key_value.split("|", 2)
            st.write(
                f"- **{concept_name}** · {subject_name} / {topic_name} "
                f"· mastery {mastery_value:.0%}"
            )
    else:
        st.info("Complete a quiz to get a study plan for your weakest concepts.")

with tab_quiz:
    c1, c2 = st.columns(2)
    subject = c1.selectbox("Subject", list(eng.data))
    topic = c2.selectbox("Topic", list(eng.data[subject]))
    c3, c4 = st.columns(2)
    difficulty = c3.selectbox("Difficulty", ["Any", "Easy", "Medium", "Hard"])
    question_type = c4.selectbox(
        "Question type", ["Short answer", "Multiple choice", "Mixed"]
    )
    n = st.slider("Number of questions", 2, 10, 5)
    if st.button("Start quiz", type="primary"):
        start_bank_quiz(subject, topic, n, difficulty, question_type)

    uploaded_notes = st.file_uploader(
        "Add your notes for answer feedback", type=["txt", "pdf"], key="student_notes"
    )
    if uploaded_notes:
        update_note_embeddings(uploaded_notes, subject)
        if ss.get("notes_error"):
            st.error(ss.notes_error)
        if ss.get("notes_chunks"):
            st.caption(f"Indexed {len(ss.notes_chunks)} note chunks.")
    else:
        ss.notes_cache_key = None
        ss.notes_chunks = []
        ss.notes_embeddings = None
        ss.notes_embedder_group = None
        ss.notes_error = None

    if st.button(
        "Generate questions from notes",
        type="secondary",
        disabled=not ss.notes_chunks,
    ):
        generate_quiz_from_notes(subject, topic, n, difficulty, question_type)

    if ss.quiz and not ss.results:
        keys = {}
        for i, q in enumerate(ss.quiz, 1):
            keys[q["id"]] = f"a_{ss.round}_{q['id']}"
            if q.get("type") == "multiple_choice":
                st.selectbox(
                    f"Q{i}. {q['question']}",
                    [MCQ_PLACEHOLDER, *q["options"]],
                    key=keys[q["id"]],
                    format_func=lambda value: (
                        "Choose an answer..." if value == MCQ_PLACEHOLDER else value
                    ),
                )
            else:
                st.text_area(
                    f"Q{i}. {q['question']}",
                    height=90,
                    key=keys[q["id"]],
                    on_change=convert_box,
                    args=(keys[q["id"]], eng.lang(q["subject"])),
                )
        if st.button("Submit answers"):
            ss.results = []
            for q in ss.quiz:
                text = ss.get(keys[q["id"]], "")
                if q.get("type") == "multiple_choice":
                    text = "" if text == MCQ_PLACEHOLDER else text
                else:
                    text = to_script(text, eng.lang(q["subject"]))
                r = eng.evaluate(
                    q,
                    text,
                    reference_vectors=ss.generated_question_refs.get(q["id"]),
                )
                eng.update_mastery(ss.mastery, q, r["score"])
                ss.results.append((q, r))
            progress_db.save_quiz_results(ss.student_id, ss.results, ss.mastery)
            st.rerun()

    if ss.results:
        st.metric(
            "Quiz score",
            f"{quiz_accuracy(ss.results):.0%}",
            help="Percentage of questions marked Correct. Partially correct answers "
            "do not count as fully correct.",
        )
        retry_questions = [
            question
            for question, result in ss.results
            if result["label"] != "Correct"
        ]
        if retry_questions and st.button(
            f"Retry {len(retry_questions)} missed question(s)",
            key=f"retry_missed_{ss.round}",
        ):
            ss.quiz = retry_questions
            ss.results = None
            ss.round += 1
            st.rerun()
        for i, (q, r) in enumerate(ss.results, 1):
            difficulty_text = f" · {q['difficulty']}" if q.get("difficulty") else ""
            with st.expander(
                f"{ICON[r['label']]} Q{i}: {q['concept']} · {r['label']}{difficulty_text}",
                expanded=r["score"] < 0.75,
            ):
                st.progress(min(max(r["score"], 0.0), 1.0))
                if q.get("type") not in {"cloze", "multiple_choice"}:
                    st.caption(f"Meaning match: {max(r['similarity'], 0):.0%} · key ideas covered: "
                               f"{len(r['matched'])}/{len(r['matched']) + len(r['missing'])}")
                st.markdown(eng.feedback(q, r))
                if r["label"] != "Correct":
                    relevant_notes = find_relevant_note_chunks(
                        q["question"], r["missing"], q["subject"]
                    )
                    if relevant_notes:
                        st.markdown("**From your notes**")
                        for chunk in relevant_notes:
                            st.markdown(chunk)
        st.subheader("Weak concepts & what to revise")
        weak = [q for q, r in ss.results if r["score"] < 0.6]
        if weak:
            st.write("Weak concepts this round: " + ", ".join(f"**{q['concept']}**" for q in weak))
        else:
            st.success("No weak concepts this round. Nice work!")
        for s, t, a, w in eng.recommend(ss.mastery):
            st.info(f"📚 Revise **{t}** ({s}) · mastery {a:.0%} · focus on: {', '.join(w)}")

with tab_prog:
    st.subheader("Attempt history")
    attempts = progress_db.get_attempt_history(ss.student_id)
    if attempts:
        history_df = pd.DataFrame(
            attempts, columns=["Time (UTC)", "Question", "Score", "Result"]
        )
        history_df["Score"] = history_df["Score"].map(lambda score: f"{score:.0%}")
        st.dataframe(history_df, hide_index=True, use_container_width=True)
    else:
        st.write("No quiz attempts yet.")

    csv_report = build_progress_csv(
        attempts, ss.mastery, study_stats, WEEKLY_QUIZ_GOAL
    )
    pdf_report = build_progress_pdf(
        attempts, ss.mastery, study_stats, WEEKLY_QUIZ_GOAL
    )
    csv_col, pdf_col = st.columns(2)
    csv_col.download_button(
        "Download CSV report",
        data=csv_report,
        file_name="learning-progress.csv",
        mime="text/csv",
    )
    pdf_col.download_button(
        "Download PDF report",
        data=pdf_report,
        file_name="learning-progress.pdf",
        mime="application/pdf",
    )

    if not ss.mastery:
        st.write("Take a quiz to see your progress.")
    else:
        df = pd.DataFrame([{"Subject": k.split("|")[0], "Topic": k.split("|")[1],
                            "Concept": k.split("|")[2], "Mastery": round(v, 2)}
                           for k, v in ss.mastery.items()]).sort_values("Mastery")
        st.bar_chart(df.set_index("Concept")["Mastery"])
        st.dataframe(df, hide_index=True, use_container_width=True)
        if st.button("Reset progress"):
            progress_db.clear_mastery(ss.student_id)
            ss.mastery, ss.quiz, ss.results, ss.seen = {}, None, None, set()
            st.rerun()

with tab_teacher:
    show_teacher_dashboard()