import csv
from io import BytesIO, StringIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_progress_csv(attempts, mastery, study_stats, weekly_goal):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        ["Record type", "Completed at (UTC)", "Question or concept", "Score", "Result"]
    )
    writer.writerow(
        ["Summary", "", "Study streak", study_stats["streak_days"], "days"]
    )
    writer.writerow(
        [
            "Summary",
            "",
            "Weekly quizzes",
            study_stats["quizzes_this_week"],
            f"goal: {weekly_goal}",
        ]
    )
    for completed_at, question, score, label in attempts:
        writer.writerow(
            ["Attempt", completed_at, question, f"{score:.0%}", label]
        )
    for concept, value in sorted(mastery.items(), key=lambda item: item[1]):
        writer.writerow(
            ["Mastery", "", concept.replace("|", " / "), f"{value:.0%}", ""]
        )
    return output.getvalue().encode("utf-8-sig")


def build_progress_pdf(attempts, mastery, study_stats, weekly_goal):
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Learning Coach Progress Report",
    )
    styles = getSampleStyleSheet()
    average_score = (
        sum(score for _, _, score, _ in attempts) / len(attempts)
        if attempts
        else None
    )
    summary = [
        ["Metric", "Value"],
        ["Question attempts", str(len(attempts))],
        [
            "Average answer score",
            f"{average_score:.0%}" if average_score is not None else "No attempts yet",
        ],
        ["Concepts tracked", str(len(mastery))],
        ["Concepts to review", str(sum(value < 0.6 for value in mastery.values()))],
        ["Current study streak", f"{study_stats['streak_days']} days"],
        [
            "Quizzes this week",
            f"{study_stats['quizzes_this_week']} / {weekly_goal}",
        ],
    ]
    summary_table = Table(summary, colWidths=[3.2 * inch, 3.2 * inch], repeatRows=1)
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#315B8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B7C7D8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story = [
        Paragraph("Learning Coach Progress Report", styles["Title"]),
        Spacer(1, 0.2 * inch),
        summary_table,
    ]

    if attempts:
        recent = [["Recent attempt", "Score", "Result"]]
        recent.extend(
            [completed_at, f"{score:.0%}", label]
            for completed_at, _, score, label in attempts[:10]
        )
        recent_table = Table(
            recent, colWidths=[3.2 * inch, 1.1 * inch, 2.1 * inch], repeatRows=1
        )
        recent_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#315B8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B7C7D8")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend([Spacer(1, 0.25 * inch), recent_table])

    document.build(story)
    return output.getvalue()
