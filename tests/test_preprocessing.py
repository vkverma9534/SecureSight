import pandas as pd
from core.preprocessing.central_preprocessing import CentralPreprocessing


def test_labelencode():
    df = pd.DataFrame(
        {
            "OS": ["Windows", "Linux", "Windows", "Mac"],
            "Severity": ["High", "Low", "Medium", "High"],
            "Attempts": [5, 2, 8, 3],
        }
    )

    processor = CentralPreprocessing(df)
    result = processor.labelencode()

    print(result)

    assert result["OS"].tolist() == [2, 0, 2, 1]
    assert result["Severity"].tolist() == [0, 1, 2, 0]
    assert result["Attempts"].tolist() == [5, 2, 8, 3]


def test_labelencode_for_nulls():
    df = pd.DataFrame(
        {
            "Name": [
                "Vikram",
                "Mayank",
                "Mayank",
                None,
                "Rahul",
                "Vikram",
                None,
                "Aman",
                "Rahul",
                "Aman",
                "Mayank",
                "Vikram",
                None,
            ],
            "Result": [
                "Ex",
                "A",
                "A",
                "F",
                None,
                "Ex",
                "B",
                "F",
                "B",
                None,
                "A",
                "Ex",
                "B",
            ],
            "Attempts": [
                5,
                2,
                8,
                3,
                1,
                6,
                4,
                7,
                2,
                9,
                5,
                3,
                8,
            ],
        }
    )

    processor = CentralPreprocessing(df)
    result = processor.labelencode()
    print(result)
    assert result["Name"].tolist() == [3, 1, 1, None, 2, 3, None, 0, 2, 0, 1, 3, None]

    assert result["Result"].tolist() == [2, 0, 0, 3, None, 2, 1, 3, 1, None, 0, 2, 1]

    assert result["Attempts"].tolist() == [5, 2, 8, 3, 1, 6, 4, 7, 2, 9, 5, 3, 8]

    assert result["Name"].isna().sum() == 3
    assert result["Result"].isna().sum() == 2


def test_get_information_from_timestamp():
    df = pd.DataFrame(
        {
            "Timestamp": [
                "2024-01-01 10:30:45",
                "2024-02-14 15:45:30",
                "2024-06-15 08:20:10",
                "2024-12-31 23:59:59",
                "2025-01-05 12:00:00",
                "2025-03-10 09:15:20",
                "2025-04-22 17:40:30",
                "2025-05-18 06:25:15",
                "2025-07-04 14:10:50",
                "2025-08-27 11:35:40",
                "2025-09-30 19:50:25",
                "2025-11-12 07:05:10",
                "2025-12-25 21:45:55",
            ],
            "Attempts": [5, 2, 8, 3, 6, 4, 7, 1, 9, 5, 3, 8, 2],
            "Severity": [
                "High",
                "Low",
                "Medium",
                "High",
                "Low",
                "Medium",
                "High",
                "Low",
                "Medium",
                "High",
                "Low",
                "Medium",
                "High",
            ],
        }
    )

    processor = CentralPreprocessing(df)
    result = processor.get_information_from_timestamp("Timestamp")

    assert result["year"].tolist() == [
        2024,
        2024,
        2024,
        2024,
        2025,
        2025,
        2025,
        2025,
        2025,
        2025,
        2025,
        2025,
        2025,
    ]
    assert result["month"].tolist() == [
        1,
        2,
        6,
        12,
        1,
        3,
        4,
        5,
        7,
        8,
        9,
        11,
        12,
    ]
    assert result["date_of_month"].tolist() == [
        1,
        14,
        15,
        31,
        5,
        10,
        22,
        18,
        4,
        27,
        30,
        12,
        25,
    ]
    assert result["day_of_week"].tolist() == [
        0,
        2,
        5,
        1,
        6,
        0,
        1,
        6,
        4,
        2,
        1,
        2,
        3,
    ]
    assert result["hour"].tolist() == [
        10,
        15,
        8,
        23,
        12,
        9,
        17,
        6,
        14,
        11,
        19,
        7,
        21,
    ]


def test_frequency_encoding():
    df = pd.DataFrame({
        "entity": (
            ["A"] * 50
            + ["B"] * 30
            + ["C"] * 15
            + ["D"] * 4
            + ["E"]
        )
    })

    processor = CentralPreprocessing(df)

    result = processor.frequency_encoding(
        column="entity",
        category_coverage_threshold=0.90,
        min_category_frequency=5,
    )

    assert set(result["entity"].unique()) == {"A", "B", "C", -1}
    assert (result["entity"].isin(["D", "E"])).sum() == 0
    assert (result["entity"] == "A").sum() == 50
    assert (result["entity"] == "B").sum() == 30
    assert (result["entity"] == "C").sum() == 15
    assert (result["entity"] == -1).sum() == 5
