
"""
StudyBuddy - Week 4 Evaluation Script

Run:
    python evaluate.py
"""

import json
from pathlib import Path

from rag import (
    answer_question,
    build_index,
    get_client,
    load_notes
)


# --------------------------------
# CONFIGURATION
# --------------------------------

EVAL_FILE = Path("eval_questions.json")
NOTES_FOLDER = Path("notes")


# --------------------------------
# LOAD EVALUATION QUESTIONS
# --------------------------------

def load_evaluation_questions():

    if not EVAL_FILE.exists():
        raise FileNotFoundError(
            "eval_questions.json not found!"
        )

    with EVAL_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError(
            "Evaluation file must contain a JSON list."
        )

    return questions


# --------------------------------
# CHECK EXPECTED KEYWORDS
# --------------------------------

def check_answer(
    answer: str,
    expected_keywords: list[str]
) -> tuple[bool, list[str]]:

    answer_lower = answer.lower()

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in answer_lower
    ]

    passed = len(matched) > 0

    return passed, matched


# --------------------------------
# MAIN EVALUATION
# --------------------------------

def main():

    print("\n" + "=" * 55)
    print("       STUDYBUDDY - EVALUATION REPORT")
    print("=" * 55)

    questions = load_evaluation_questions()

    documents = load_notes(NOTES_FOLDER)

    if not documents:
        print("ERROR: No notes found in the notes folder.")
        return

    print(f"\nLoaded notes: {len(documents)}")
    print(f"Test questions: {len(questions)}")

    client = get_client()

    print("\nBuilding RAG index...")

    index = build_index(
        documents,
        client=client
    )

    total = len(questions)
    passed_count = 0
    failed_count = 0

    print("\nStarting evaluation...\n")

    for number, item in enumerate(
        questions,
        start=1
    ):

        question = item["question"]

        expected = item.get(
            "expected_keywords",
            []
        )

        print("-" * 55)
        print(f"TEST {number}/{total}")
        print(f"Question: {question}")

        try:

            answer, matches = answer_question(
                question,
                index,
                client=client
            )

            passed, matched = check_answer(
                answer,
                expected
            )

            print(f"Answer: {answer[:300]}")

            print(
                f"Expected keywords: {expected}"
            )

            print(
                f"Matched keywords: {matched}"
            )

            if passed:

                print("RESULT: PASS")
                passed_count += 1

            else:

                print("RESULT: FAIL")
                failed_count += 1

        except Exception as error:

            print(f"ERROR: {error}")
            print("RESULT: FAIL")

            failed_count += 1

    # --------------------------------
    # FINAL REPORT
    # --------------------------------

    percentage = (
        passed_count / total * 100
        if total > 0
        else 0
    )

    print("\n" + "=" * 55)
    print("             FINAL RESULTS")
    print("=" * 55)

    print(f"Total tests : {total}")
    print(f"Passed      : {passed_count}")
    print(f"Failed      : {failed_count}")
    print(f"Accuracy    : {percentage:.2f}%")

    print("=" * 55)

    if failed_count == 0 and total > 0:
        print("Excellent! All evaluation tests passed.")
    else:
        print("Review failed answers and improve your RAG pipeline.")

    print("=" * 55)


# --------------------------------
# ENTRY POINT
# --------------------------------

if __name__ == "__main__":
    main()
