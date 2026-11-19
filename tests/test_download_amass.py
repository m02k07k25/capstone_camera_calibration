"""AMASS/SMPL downloader: login-page detection, safe extraction, checkpoint folder names."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from capstone_imu.tools import download_amass as dl


class FakeResponse:
    def __init__(self, body: bytes, content_type: str):
        self.stream = io.BytesIO(body)
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}

    def read(self, size=-1):
        return self.stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener_for(body, content_type):
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse(body, content_type)
    return opener, requests


def make_tar(path, entries):
    with tarfile.open(path, "w:bz2") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class DownloadAmassTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_login_page_is_rejected(self):
        opener, requests = opener_for(b"<html>login</html>", "text/html")
        with self.assertRaisesRegex(SystemExit, "text/html"):
            dl.download("amass", dl.amass_sfile("KIT"), self.tmp / "KIT.tar.bz2", "u", "p&=x", opener=opener)
        self.assertFalse((self.tmp / "KIT.tar.bz2").exists())
        self.assertEqual(requests[0].data, b"username=u&password=p%26%3Dx")
        self.assertIn("sfile=amass_per_dataset%2Fsmplh%2Fgender_specific%2Fmosh_results%2FKIT.tar.bz2",
                      requests[0].full_url)

    def test_archive_download_is_saved_once(self):
        body = b"BZh91AY" + b"x" * 5000
        opener, _ = opener_for(body, "application/octet-stream")
        out = dl.download("amass", dl.amass_sfile("KIT"), self.tmp / "KIT.tar.bz2", "u", "p", opener=opener, chunk=1000)
        self.assertEqual(out.read_bytes(), body)
        self.assertEqual(dl.download("amass", dl.amass_sfile("KIT"), out, "u", "p", opener=None), out)

    def test_bmlrub_is_renamed_to_checkpoint_folder(self):
        archive = self.tmp / "BMLrub.tar.bz2"
        make_tar(archive, {"BMLrub/rub001/0001_poses.npz": b"a", "BMLrub/rub002/0002_poses.npz": b"b"})
        final = dl.extract_amass(archive, self.tmp / "AMASS", "BMLrub")
        self.assertEqual(final, self.tmp / "AMASS" / "BioMotionLab_NTroje")
        self.assertEqual((final / "rub001" / "0001_poses.npz").read_bytes(), b"a")
        self.assertEqual(dl.extract_amass(archive, self.tmp / "AMASS", "BMLrub"), final)

    def test_archive_without_dataset_folder_goes_under_name(self):
        archive = self.tmp / "KIT.tar.bz2"
        make_tar(archive, {"3/walk_poses.npz": b"a", "4/wave_poses.npz": b"b"})
        final = dl.extract_amass(archive, self.tmp / "AMASS", "KIT")
        self.assertTrue((final / "3" / "walk_poses.npz").exists() and (final / "4" / "wave_poses.npz").exists())

    def test_path_traversal_is_rejected(self):
        archive = self.tmp / "evil.tar.bz2"
        make_tar(archive, {"ACCAD/../../evil.txt": b"x"})
        with self.assertRaisesRegex(SystemExit, "허용하지 않는"):
            dl.extract_amass(archive, self.tmp / "AMASS", "ACCAD")
        self.assertFalse((self.tmp / "evil.txt").exists())

    def test_smpl_models_are_renamed_for_smplx(self):
        archive = self.tmp / dl.SMPL_ARCHIVE
        with zipfile.ZipFile(archive, "w") as bundle:
            for key in ("neutral", "f", "m"):
                bundle.writestr(f"SMPL_python_v.1.1.0/smpl/models/basicmodel_{key}_lbs_10_207_0_v1.1.0.pkl", key)
            bundle.writestr("SMPL_python_v.1.1.0/readme.txt", "x")
        dl.install_smpl(archive, self.tmp / "models" / "smpl")
        for key, name in dl.SMPL_TARGETS.items():
            self.assertEqual((self.tmp / "models" / "smpl" / name).read_text(), key)


if __name__ == "__main__":
    unittest.main()
