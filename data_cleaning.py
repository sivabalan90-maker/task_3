import csv
import re
from collections import Counter
from pathlib import Path
from statistics import median


INPUT_FILE = Path("train.csv")
OUTPUT_FILE = Path("cleaned_titanic.csv")

TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Jonkheer": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
}

SEX_ENCODING = {"female": 0, "male": 1}
EMBARKED_ENCODING = {"C": 0, "Q": 1, "S": 2}
TITLE_ENCODING = {"Master": 0, "Miss": 1, "Mr": 2, "Mrs": 3, "Rare": 4}
DECK_ENCODING = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "T": 7, "Unknown": 8}


def clean_text(value):
    return " ".join((value or "").strip().split())


def to_int(value, default=0):
    value = clean_text(value)
    return int(float(value)) if value else default


def to_float(value):
    value = clean_text(value)
    return float(value) if value else None


def mode(values, default="Unknown"):
    counts = Counter(value for value in values if value not in ("", None))
    return counts.most_common(1)[0][0] if counts else default


def get_title(name):
    match = re.search(r",\s*([^.]*)\.", name)
    title = clean_text(match.group(1)) if match else "Unknown"
    return TITLE_MAP.get(title, title if title in TITLE_ENCODING else "Rare")


def get_deck(cabin):
    cabin = clean_text(cabin)
    return cabin[0].upper() if cabin else "Unknown"


def age_group(age):
    if age < 13:
        return "Child"
    if age < 20:
        return "Teen"
    if age < 60:
        return "Adult"
    return "Senior"


def fare_group(fare):
    if fare <= 10:
        return "Low"
    if fare <= 30:
        return "Medium"
    if fare <= 100:
        return "High"
    return "VeryHigh"


def load_rows():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} was not found in this folder.")

    with INPUT_FILE.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def clean_dataset(rows):
    ages = [to_float(row.get("Age")) for row in rows if to_float(row.get("Age")) is not None]
    fares = [to_float(row.get("Fare")) for row in rows if to_float(row.get("Fare")) is not None]

    median_age = median(ages) if ages else 0
    median_fare = median(fares) if fares else 0
    common_embarked = mode((clean_text(row.get("Embarked")) for row in rows), default="S")

    cleaned_rows = []
    for row in rows:
        passenger_id = to_int(row.get("PassengerId"))
        survived = to_int(row.get("Survived"))
        pclass = to_int(row.get("Pclass"))
        name = clean_text(row.get("Name"))
        sex = clean_text(row.get("Sex")).lower()
        age = to_float(row.get("Age"))
        sibsp = to_int(row.get("SibSp"))
        parch = to_int(row.get("Parch"))
        ticket = clean_text(row.get("Ticket"))
        fare = to_float(row.get("Fare"))
        cabin = clean_text(row.get("Cabin"))
        embarked = clean_text(row.get("Embarked")) or common_embarked

        age = age if age is not None else median_age
        fare = fare if fare is not None else median_fare
        title = get_title(name)
        deck = get_deck(cabin)
        family_size = sibsp + parch + 1

        cleaned_rows.append(
            {
                "PassengerId": passenger_id,
                "Survived": survived,
                "Pclass": pclass,
                "Name": name,
                "Title": title,
                "Title_encoded": TITLE_ENCODING.get(title, TITLE_ENCODING["Rare"]),
                "Sex": sex,
                "Sex_encoded": SEX_ENCODING.get(sex, -1),
                "Age": round(age, 1),
                "AgeGroup": age_group(age),
                "SibSp": sibsp,
                "Parch": parch,
                "FamilySize": family_size,
                "IsAlone": 1 if family_size == 1 else 0,
                "Ticket": ticket,
                "TicketPrefix": ticket.split()[0] if " " in ticket else "None",
                "Fare": round(fare, 4),
                "FareGroup": fare_group(fare),
                "Cabin": cabin or "Unknown",
                "Deck": deck,
                "Deck_encoded": DECK_ENCODING.get(deck, DECK_ENCODING["Unknown"]),
                "Embarked": embarked,
                "Embarked_encoded": EMBARKED_ENCODING.get(embarked, -1),
            }
        )

    return cleaned_rows


def save_rows(rows):
    if not rows:
        raise ValueError("No rows were found to clean.")

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_rows()
    cleaned_rows = clean_dataset(rows)
    save_rows(cleaned_rows)

    print(f"Input rows: {len(rows)}")
    print(f"Output rows: {len(cleaned_rows)}")
    print(f"Cleaned data saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
