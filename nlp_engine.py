"""NLP engine: question generation, semantic answer evaluation,
mistake identification and personalised feedback (English, Hindi, Kannada)."""
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "questions.json"
SPLIT = re.compile(r"[\s,.;:!?()\[\]{}\"'“”‘’।|/\\\-–—−=+*<>]+")
SENT = re.compile(r"(?<=[.!?।])\s+")


def _raw():
    """Merge every *.json file in the data folder (subjects and languages)."""
    subjects, langs = {}, {}
    for f in sorted(DATA.parent.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for sub, topics in d.get("subjects", {}).items():
            subjects.setdefault(sub, {}).update(topics)
        langs.update(d.get("languages", {}))
    return subjects, langs


def load_data():
    return _raw()[0]


def load_languages():
    return _raw()[1]


def concept_key(q):
    return f"{q['subject']}|{q['topic']}|{q['concept']}"


def quiz_accuracy(results):
    if not results:
        return 0.0
    return sum(result["label"] == "Correct" for _, result in results) / len(results)


def weakest_concepts(mastery, limit=3):
    return sorted(mastery.items(), key=lambda item: item[1])[:limit]


# ---------- Unicode-aware text helpers (work for Latin, Devanagari, Kannada) ----------
def tokens(text):
    return [t for t in SPLIT.split(text.lower()) if t and any(c.isalnum() for c in t)]


def _stem(w):
    if not w.isascii():
        return w
    for s in ("ing", "ed", "es", "s", "e"):
        if len(w) > len(s) + 2 and w.endswith(s):
            return w[: -len(s)]
    return w


def stems(text):
    return [_stem(w) for w in tokens(text)]


def _bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _close(a, b):
    """Fuzzy match for inflected Hindi/Kannada words (shared prefix or similar letters)."""
    if a == b:
        return True
    if a.isascii() and b.isascii():
        return False
    n = min(len(a), len(b))
    if n < 2:
        return False
    cp = 0
    for x, y in zip(a, b):
        if x != y:
            break
        cp += 1
    if cp >= max(3, math.ceil(0.7 * n)):
        return True
    A, B = _bigrams(a), _bigrams(b)
    return bool(A and B) and 2 * len(A & B) / (len(A) + len(B)) >= 0.75


def has_phrase(phrase, text_stems):
    """True if every word of `phrase` appears (exactly or fuzzily) in the text."""
    st = set(text_stems)
    return all(k in st if k.isascii() else any(_close(k, t) for t in st) for k in stems(phrase))


def _wordch(c):
    return c.isalnum() or unicodedata.category(c).startswith("M")


class Embedder:
    """Sentence-BERT embeddings (English or multilingual); TF-IDF fallback if unavailable."""
    MODELS = {"en": ("all-MiniLM-L6-v2", (0.22, 0.65)),
              "multi": ("paraphrase-multilingual-MiniLM-L12-v2", (0.25, 0.70))}

    def __init__(self, corpus, group="en"):
        self.kind, self.range = "tfidf", (0.05, 0.55)
        try:
            from sentence_transformers import SentenceTransformer
            name, rng = self.MODELS[group]
            self.model = SentenceTransformer(name)
            self.kind, self.range = "sbert", rng
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(tokenizer=stems, lowercase=False, token_pattern=None,
                                       ngram_range=(1, 2), sublinear_tf=True).fit(corpus)

    def encode(self, texts):
        if self.kind == "sbert":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True))
        return self.vec.transform(texts).toarray()


class Engine:
    # (meaning weight, key-idea weight): embeddings are weaker for Hindi/Kannada
    WEIGHTS = {"en": (0.7, 0.3), "hi": (0.6, 0.4), "kn": (0.45, 0.55)}

    def __init__(self, data, langs=None):
        self.data, self.langs = data, langs or {}
        self.all_q = [dict(q, subject=s, topic=t)
                      for s, ts in data.items() for t, qs in ts.items() for q in qs]
        self._embs, self._ready = {}, set()
        self.ref, self.ref2, self.kw_cache = {}, {}, {}
        self.prepare(next(iter(data)))

    # ---------- Language / model handling (models load lazily per language group) ----------
    def lang(self, subject):
        return self.langs.get(subject, "en")

    def group(self, subject):
        return "en" if self.lang(subject) == "en" else "multi"

    def embedder(self, subject):
        g = self.group(subject)
        if g not in self._embs:
            corpus = [q["answer"] + " " + q["explanation"] for q in self.all_q
                      if self.group(q["subject"]) == g]
            self._embs[g] = Embedder(corpus, g)
        return self._embs[g]

    def label(self, subject):
        g = self.group(subject)
        if g not in self._embs:
            return "language model loads on first quiz"
        kind = self._embs[g].kind
        return ("multilingual Sentence-BERT" if g == "multi" else "Sentence-BERT") if kind == "sbert" else "TF-IDF fallback"

    def mismatched_note_subject(self, note_embeddings, selected_subject):
        embedder = self.embedder(selected_subject)
        notes = np.asarray(note_embeddings)
        if embedder.kind != "sbert" or notes.ndim != 2 or not len(notes):
            return None

        subject_scores = {}
        for candidate_subject, topics in self.data.items():
            if self.group(candidate_subject) != self.group(selected_subject):
                continue
            references = [
                f"{topic}. {question['concept']}. {question['question']} "
                f"{question['answer']} {question['explanation']}"
                for topic, questions in topics.items()
                for question in questions
            ]
            if references:
                reference_vectors = embedder.encode(references)
                subject_scores[candidate_subject] = (
                    notes @ np.asarray(reference_vectors).T
                ).max(axis=1)

        if selected_subject not in subject_scores or len(subject_scores) < 2:
            return None

        votes = {}
        for index, selected_score in enumerate(subject_scores[selected_subject]):
            other_subject, other_score = max(
                (
                    (candidate, scores[index])
                    for candidate, scores in subject_scores.items()
                    if candidate != selected_subject
                ),
                key=lambda item: item[1],
            )
            if other_score >= 0.45 and other_score - selected_score >= 0.1:
                votes[other_subject] = votes.get(other_subject, 0) + 1

        if not votes:
            return None
        most_likely = max(votes, key=votes.get)
        return (
            most_likely
            if votes[most_likely] >= math.ceil(len(notes) / 2)
            else None
        )

    def prepare(self, subject):
        if subject in self._ready:
            return
        e = self.embedder(subject)
        qs = [q for q in self.all_q if q["subject"] == subject]
        r1 = e.encode([q["answer"] for q in qs])
        r2 = e.encode([q["answer"] + " " + q["explanation"] for q in qs])
        for i, q in enumerate(qs):
            self.ref[q["id"]], self.ref2[q["id"]] = r1[i], r2[i]
        self._ready.add(subject)

    # ---------- Question generation ----------
    @staticmethod
    def cloze_options(q):
        """Every possible fill-in-the-blank question for a concept (sentence x keyword)."""
        out = []
        for i, sent in enumerate(SENT.split(q["explanation"] + " " + q["answer"])):
            if len(sent.split()) < 6:
                continue
            low = sent.lower()
            for j, kw in enumerate(q["keywords"]):
                k = kw.lower()
                idx = low.find(k)
                while idx > 0 and _wordch(low[idx - 1]):
                    idx = low.find(k, idx + 1)
                if idx < 0:
                    continue
                end = idx + len(k)
                while end < len(sent) and _wordch(sent[end]):
                    end += 1
                out.append({**q, "id": f"{q['id']}-c{i}-{j}", "type": "cloze",
                            "source_id": q.get("source_id", q["id"]),
                            "question": "Fill in the blank: " + sent[:idx] + "_____" + sent[end:],
                            "answer": kw, "keywords": [kw]})
        return out

    @staticmethod
    def question_difficulty(question, topic_questions):
        complexity = lambda item: (
            len(item["answer"].split()) + 4 * len(item["keywords"])
        )
        ranked = sorted(topic_questions, key=lambda item: (complexity(item), item["id"]))
        rank = next(
            (index for index, item in enumerate(ranked) if item["id"] == question["id"]),
            0,
        )
        level_index = round(rank * 2 / max(len(ranked) - 1, 1))
        return ("Easy", "Medium", "Hard")[level_index]

    @staticmethod
    def make_multiple_choice(question, topic_questions, rng):
        answer = question["answer"]
        if question.get("type") == "cloze":
            candidates = [
                keyword
                for other in topic_questions
                for keyword in other["keywords"]
            ]
        else:
            candidates = [other["answer"] for other in topic_questions]

        distractors, seen = [], {answer.casefold()}
        for candidate in candidates:
            normalized = candidate.casefold()
            if normalized != answer.casefold() and normalized not in seen:
                distractors.append(candidate)
                seen.add(normalized)
        distractors = rng.sample(distractors, min(3, len(distractors)))
        options = [answer, *distractors]
        rng.shuffle(options)
        return {**question, "type": "multiple_choice", "options": options}

    def generate_questions(
        self,
        subject,
        topic,
        n,
        mastery,
        seen=None,
        seed=None,
        difficulty="Any",
        question_type="Short answer",
    ):
        """Mix of bank questions and generated cloze questions, favouring weak
        concepts and avoiding questions already asked in this session."""
        rng, seen = random.Random(seed), seen or set()
        topic_questions = [
            q for q in self.all_q if q["subject"] == subject and q["topic"] == topic
        ]
        bank = [
            {
                **question,
                "difficulty": self.question_difficulty(question, topic_questions),
            }
            for question in topic_questions
        ]
        if difficulty != "Any":
            bank = [question for question in bank if question["difficulty"] == difficulty]
        weight = lambda q: (1.1 - mastery.get(concept_key(q), 0.3)) * (0.15 if q["id"] in seen else 1)
        n_cloze = n // 2 if n >= 3 else 0
        pool, quiz = bank[:], []
        for _ in range(min(n - n_cloze, len(bank))):
            q = rng.choices(pool, [weight(x) for x in pool])[0]
            pool.remove(q)
            quiz.append(q)
        opts = [c for q in bank for c in self.cloze_options(q)]
        fresh = [c for c in opts if c["id"] not in seen] or opts
        while len(quiz) < n and fresh:
            c = rng.choices(fresh, [weight(x) for x in fresh])[0]
            fresh.remove(c)
            quiz.append(c)
        candidates = bank + opts
        while len(quiz) < n and candidates:
            source = rng.choice(candidates)
            quiz.append(
                {
                    **source,
                    "id": f"{source['id']}-repeat-{len(quiz)}",
                    "source_id": source.get("source_id", source["id"]),
                }
            )
        if question_type == "Multiple choice":
            quiz = [
                self.make_multiple_choice(question, topic_questions, rng)
                for question in quiz
            ]
        elif question_type == "Mixed":
            quiz = [
                self.make_multiple_choice(question, topic_questions, rng)
                if index % 2
                else question
                for index, question in enumerate(quiz)
            ]
        rng.shuffle(quiz)
        return quiz

    # ---------- Answer evaluation + mistake identification ----------
    def _sim(self, v, qid):
        return float(max(v @ self.ref[qid], v @ self.ref2[qid]))

    def _matched_keywords(self, q, text):
        """Keyword found by word (fuzzy for Hindi/Kannada) or, with Sentence-BERT, by meaning."""
        ts = stems(text)
        matched = [k for k in q["keywords"] if has_phrase(k, ts)]
        rest = [k for k in q["keywords"] if k not in matched]
        emb = self.embedder(q["subject"])
        if rest and emb.kind == "sbert":
            words = tokens(text)
            phrases = {" ".join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
            phrases = [p for p in phrases if len(p) > 2][:300]
            if phrases:
                pv = emb.encode(phrases)
                for k in rest:
                    key = (self.group(q["subject"]), k)
                    if key not in self.kw_cache:
                        self.kw_cache[key] = emb.encode([k])[0]
                    if float((pv @ self.kw_cache[key]).max()) >= 0.6:
                        matched.append(k)
        return [k for k in q["keywords"] if k in matched]

    def evaluate(self, q, student, reference_vectors=None):
        text = student.strip()
        res = {"score": 0.0, "label": "Incorrect", "similarity": 0.0,
               "matched": [], "missing": list(q["keywords"]), "confused_with": None}
        if q.get("type") == "multiple_choice":
            correct = bool(text) and text == q["answer"]
            res.update(
                score=1.0 if correct else 0.0,
                label="Correct" if correct else "Too brief" if not text else "Incorrect",
                similarity=1.0 if correct else 0.0,
                matched=list(q["keywords"]) if correct else [],
                missing=[] if correct else list(q["keywords"]),
            )
            return res
        if q.get("type") == "cloze":
            ok = has_phrase(q["answer"], stems(text))
            res.update(score=1.0 if ok else 0.0, label="Correct" if ok else "Incorrect",
                       matched=q["keywords"] if ok else [], missing=[] if ok else q["keywords"])
            return res
        if not text:
            res.update(score=0.0, label="Too brief")
            return res
        min_words = 1 if len(q["answer"].split()) <= 5 else 3
        if len(text.split()) < min_words:
            res.update(score=0.1, label="Too brief")
            return res

        self.prepare(q["subject"])
        emb, lang = self.embedder(q["subject"]), self.lang(q["subject"])
        v = emb.encode([text])[0]
        if reference_vectors is None:
            sim = self._sim(v, q.get("source_id", q["id"]))
        else:
            sim = float(max(v @ reference_vectors[0], v @ reference_vectors[1]))
        lo, hi = emb.range
        sem = float(np.clip((sim - lo) / (hi - lo), 0, 1))
        matched = self._matched_keywords(q, text)
        missing = [k for k in q["keywords"] if k not in matched]
        w_sem, w_key = self.WEIGHTS.get(lang, self.WEIGHTS["en"])
        score = w_sem * sem + w_key * len(matched) / len(q["keywords"])
        if lang != "en" and not missing:      # all key ideas present: weak embeddings shouldn't block credit
            score = max(score, 0.72)

        confused = None
        if score < 0.6:  # is the answer closer to a *different* concept?
            best, best_sim = None, -1
            source_id = q.get("source_id", q["id"])
            for o in self.all_q:
                if o["id"] != source_id and o["subject"] == q["subject"]:
                    s = self._sim(v, o["id"])
                    if s > best_sim:
                        best, best_sim = o, s
            if best and best_sim > sim + 0.08:
                confused = best

        label = ("Concept confusion" if confused else "Correct" if score >= 0.7
                 else "Partially correct" if score >= 0.4 else "Incorrect")
        res.update(score=score, label=label, similarity=sim, matched=matched,
                   missing=missing, confused_with=confused)
        return res

    # ---------- Personalised feedback ----------
    @staticmethod
    def update_mastery(mastery, q, score):
        k = concept_key(q)
        mastery[k] = 0.6 * mastery.get(k, 0.3) + 0.4 * score

    @staticmethod
    def feedback(q, r):
        lab, out = r["label"], []
        if lab == "Correct":
            out.append("Great answer.")
        elif lab == "Partially correct":
            out.append("You’re on the right track, but part of the idea is missing.")
        elif lab == "Concept confusion":
            c = r["confused_with"]
            out.append(f"Your answer sounds more like **{c['concept']}** ({c['topic']}) "
                       f"than **{q['concept']}**. These are easy to mix up.")
        elif lab == "Too brief":
            out.append("Try a fuller answer: two or three sentences work best.")
        else:
            out.append("This concept needs revision.")
        if r["missing"] and q.get("type") != "cloze" and lab != "Correct":
            out.append("Ideas you could add: " + ", ".join(f"`{m}`" for m in r["missing"]))
        if lab != "Correct":
            out.append(f"**Model answer:** {q['answer']}")
        out.append(f"**Why:** {q['explanation']}")
        return "\n\n".join(out)

    def recommend(self, mastery, threshold=0.6):
        """Topics to revise, weakest first, with their weak concepts."""
        topics = {}
        for key, m in mastery.items():
            s, t, c = key.split("|")
            topics.setdefault((s, t), []).append((c, m))
        recs = []
        for (s, t), items in topics.items():
            avg = sum(m for _, m in items) / len(items)
            weak = [c for c, m in items if m < threshold]
            if weak:
                recs.append((s, t, avg, weak))
        return sorted(recs, key=lambda r: r[2])