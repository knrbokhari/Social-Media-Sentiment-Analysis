import re


def clean_text(value: object) -> str:
    """Normalize tweet text consistently for training and inference."""
    text = str(value).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    return re.sub(r"\s+", " ", text).strip()
