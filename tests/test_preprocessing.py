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
