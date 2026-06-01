import json
import os

def search_fraud_signs(user_story: str):
    """
    So khớp câu chuyện người dùng với
    các mẫu lừa đảo trong dữ liệu.
    """

    data_path = os.path.join(
        "data",
        "fraud_cases.json"
    )

    with open(
        data_path,
        "r",
        encoding="utf-8"
    ) as f:
        fraud_cases = json.load(f)

    matches = []

    for case in fraud_cases:

        score = 0
        matched_signs = []

        for sign in case["signs"]:

            if sign.lower() in user_story.lower():

                score += 1
                matched_signs.append(sign)

        if score > 0:

            matches.append({
                "case": case["title"],
                "score": score,
                "matched_signs": matched_signs
            })

    if not matches:
        return "No matching fraud patterns found."

    return str(matches)