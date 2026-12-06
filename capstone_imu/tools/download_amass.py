"""Download the AMASS subsets and SMPL body model used by the released checkpoints.

The checkpoints in ``outputs/models/`` (see ``source_group_splits``) were trained on
AMASS ACCAD, BMLrub (folder name ``BioMotionLab_NTroje``) and KIT, SMPL+H
gender-specific files, with the SMPL v1.1.0 body models.

AMASS and SMPL are licensed data. Each user needs accounts on amass.is.tue.mpg.de
and smpl.is.tue.mpg.de and must accept both licences there. Credentials come from
AMASS_USERNAME/AMASS_PASSWORD and SMPL_USERNAME/SMPL_PASSWORD, or are prompted
for. They are sent only to download.is.tue.mpg.de and are never written to disk.

    python -m capstone_imu.tools.download_amass                 # ACCAD, BMLrub, KIT + SMPL
    python -m capstone_imu.tools.download_amass --datasets CMU  # extra subsets, names as on the AMASS page
"""
from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile


DOWNLOAD_URL = "https://download.is.tue.mpg.de/download.php"
DEFAULT_DATASETS = ("ACCAD", "BMLrub", "KIT")
# Older AMASS releases, and therefore the checkpoints' source groups, use this name.
LEGACY_NAMES = {"BMLrub": "BioMotionLab_NTroje"}
SMPL_ARCHIVE = "SMPL_python_v.1.1.0.zip"
SMPL_MODEL = re.compile(r"basicmodel_(neutral|f|m)_lbs_10_207_0_v1\.[01]\.0\.pkl$", re.IGNORECASE)
SMPL_TARGETS = {"neutral": "SMPL_NEUTRAL.pkl", "f": "SMPL_FEMALE.pkl", "m": "SMPL_MALE.pkl"}
MAGIC = {".tar.bz2": b"BZh", ".zip": b"PK\x03\x04"}
USER_AGENT = "Mozilla/5.0 (compatible; capstone-imu-downloader)"


def amass_sfile(name: str) -> str:
    return f"amass_per_dataset/smplh/gender_specific/mosh_results/{name}.tar.bz2"


def has_magic(path: Path, suffix: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file.read(len(MAGIC[suffix])) == MAGIC[suffix]


def download(domain: str, sfile: str, destination: Path, username: str, password: str,
             opener=urllib.request.urlopen, chunk: int = 1 << 20) -> Path:
    suffix = ".tar.bz2" if sfile.endswith(".tar.bz2") else ".zip"
    if has_magic(destination, suffix):
        print(f"이미 받음: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode({"domain": domain, "sfile": sfile})
    body = urllib.parse.urlencode({"username": username, "password": password}).encode()
    request = urllib.request.Request(f"{DOWNLOAD_URL}?{query}", data=body, method="POST",
                                     headers={"User-Agent": USER_AGENT})
    partial = destination.with_name(destination.name + ".part")
    with opener(request, timeout=120) as response:
        head = response.read(len(MAGIC[suffix]))
        if head != MAGIC[suffix]:
            kind = response.headers.get("Content-Type", "unknown")
            raise SystemExit(f"{sfile}: 압축 파일 대신 {kind} 응답을 받았습니다. 계정 ID/비밀번호, "
                             f"{domain} 사이트 라이선스 동의, 데이터셋 이름을 확인하세요.")
        total = int(response.headers.get("Content-Length") or 0)
        done, reported = len(head), 0
        with partial.open("wb") as output:
            output.write(head)
            while block := response.read(chunk):
                output.write(block)
                done += len(block)
                if done - reported >= 100 << 20:
                    reported = done
                    share = f" / {total / 2**30:.2f} GB" if total else ""
                    print(f"  {destination.name}: {done / 2**30:.2f} GB{share}", file=sys.stderr, flush=True)
    if total and done != total:
        raise SystemExit(f"{destination.name}: 다운로드가 끊겼습니다 ({done}/{total} bytes). 다시 실행하세요.")
    partial.replace(destination)
    print(f"받음: {destination} ({done / 2**20:.0f} MB)")
    return destination


def _safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = tar.getmembers()
    for member in members:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
            raise SystemExit(f"압축 파일에 허용하지 않는 항목이 있습니다: {member.name}")
    return members


def extract_amass(archive: Path, root: Path, name: str, legacy_names: bool = True) -> Path:
    final = root / (LEGACY_NAMES.get(name, name) if legacy_names else name)
    if final.is_dir() and any(final.rglob("*_poses.npz")):
        print(f"이미 풀림: {final}")
        return final
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        members = _safe_members(tar)
        parts = [PurePosixPath(m.name).parts for m in members]
        tops = {p[0] for p in parts if p}
        # Archives normally hold one dataset folder; otherwise keep files under the dataset name.
        single = len(tops) == 1 and all(len(p) > 1 for p, m in zip(parts, members) if m.isfile())
        target = root if single else root / name
        print(f"압축 해제: {archive.name} → {target}")
        tar.extractall(target, members=members)
    extracted = root / next(iter(tops)) if single else target
    if extracted != final:
        if final.exists():
            raise SystemExit(f"{final}이 이미 있어 {extracted}의 이름을 바꿀 수 없습니다.")
        extracted.rename(final)
    return final


def install_smpl(archive: Path, smpl_dir: Path) -> list[Path]:
    smpl_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        found = {}
        for info in bundle.infolist():
            match = SMPL_MODEL.search(info.filename)
            if match:
                found[match.group(1).lower()] = info
        missing = sorted(set(SMPL_TARGETS) - set(found))
        if missing:
            pkls = [i.filename for i in bundle.infolist() if i.filename.lower().endswith(".pkl")]
            raise SystemExit(f"{archive.name}에서 SMPL 모델 {missing}을 찾지 못했습니다. pkl 목록: {pkls}")
        written = []
        for key, info in found.items():
            target = smpl_dir / SMPL_TARGETS[key]
            with bundle.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            written.append(target)
    print("SMPL 모델 설치: " + ", ".join(str(p) for p in sorted(written)))
    return written


def credentials(prefix: str, site: str, same_as=None) -> tuple[str, str]:
    username, password = os.environ.get(f"{prefix}_USERNAME"), os.environ.get(f"{prefix}_PASSWORD")
    if username and password:
        return username, password
    if same_as is not None:
        username = input(f"{site} 계정 ID (Enter: AMASS 계정과 같음): ").strip()
        if not username:
            return same_as
    else:
        username = input(f"{site} 계정 ID(이메일): ").strip()
    return username, getpass.getpass(f"{site} 비밀번호: ")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                        help="AMASS 데이터셋 이름(AMASS 다운로드 페이지 표기). 기본: 체크포인트 학습에 쓴 3개")
    parser.add_argument("--amass-root", type=Path, default=Path("data/raw/AMASS"))
    parser.add_argument("--smpl-dir", type=Path, default=Path("models/smpl"))
    parser.add_argument("--downloads", type=Path, default=Path("data/raw/downloads"))
    parser.add_argument("--skip-smpl", action="store_true", help="SMPL 모델은 받지 않음")
    parser.add_argument("--no-extract", action="store_true", help="압축만 받고 풀지 않음")
    parser.add_argument("--keep-new-names", action="store_true",
                        help="BMLrub 폴더 이름을 BioMotionLab_NTroje로 바꾸지 않음(체크포인트 분할과 달라짐)")
    parser.add_argument("--list", action="store_true", help="받을 URL만 출력")
    args = parser.parse_args(argv)
    for name in args.datasets:
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            parser.error(f"잘못된 데이터셋 이름: {name}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    jobs = [("amass", amass_sfile(name), args.downloads / f"{name}.tar.bz2", name) for name in args.datasets]
    if not args.skip_smpl:
        jobs.append(("smpl", SMPL_ARCHIVE, args.downloads / SMPL_ARCHIVE, None))
    if args.list:
        for domain, sfile, destination, _ in jobs:
            print(f"{DOWNLOAD_URL}?{urllib.parse.urlencode({'domain': domain, 'sfile': sfile})} -> {destination}")
        return 0
    print("AMASS·SMPL 계정이 필요합니다(각 사이트에서 가입 후 라이선스 동의).")
    amass = credentials("AMASS", "AMASS")
    smpl = None if args.skip_smpl else credentials("SMPL", "SMPL", same_as=amass)
    for domain, sfile, destination, name in jobs:
        archive = download(domain, sfile, destination, *(amass if domain == "amass" else smpl))
        if domain == "smpl":
            install_smpl(archive, args.smpl_dir)
        elif not args.no_extract:
            extract_amass(archive, args.amass_root, name, legacy_names=not args.keep_new_names)
    print("\n다음 단계:\n"
          f"  python -m capstone_imu amass-select --amass-root {args.amass_root}\n"
          f"  python -m capstone_imu amass-build --amass-root {args.amass_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
