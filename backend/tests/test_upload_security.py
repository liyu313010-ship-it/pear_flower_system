import zipfile

import pytest
from utils.upload_security import safe_filename, validate_zip_archive


def test_safe_filename_strips_client_paths():
    assert safe_filename(r"C:\fakepath\flower.jpg") == "flower.jpg"
    assert safe_filename("../../flower.jpg") == "flower.jpg"


def test_zip_rejects_parent_path(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../outside.txt", "bad")

    with pytest.raises(ValueError, match="不安全路径"):
        validate_zip_archive(archive)
