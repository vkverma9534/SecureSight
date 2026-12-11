import pandas as pd

from core.preprocessing.central_preprocessing import CentralPreprocessing


def test_labelencode():
    df = pd.DataFrame({
        "OS": ["Windows", "Linux", "Windows", "Mac"],
        "Severity": ["High", "Low", "Medium", "High"],
        "Attempts": [5, 2, 8, 3],
    })

    processor = CentralPreprocessing(df)
    result = processor.labelencode()

    print(result)

    assert result["OS"].tolist() == [2, 0, 2, 1]
    assert result["Severity"].tolist() == [0, 1, 2, 0]
    assert result["Attempts"].tolist() == [5, 2, 8, 3]