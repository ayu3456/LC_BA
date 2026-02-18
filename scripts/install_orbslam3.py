#!/usr/bin/env python3
"""
ORB-SLAM3 Installation Helper
================================
Automates the ORB-SLAM3 build process on Ubuntu 20.04.

Usage:
    python scripts/install_orbslam3.py --prefix /opt/ORB_SLAM3
    python scripts/install_orbslam3.py --check   # Check existing installation
"""

import argparse
import os
import subprocess
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("orbslam3_installer")


ORBSLAM3_REPO = "https://github.com/UZ-SLAMLab/ORB_SLAM3.git"
VOCAB_URL = ("https://raw.githubusercontent.com/UZ-SLAMLab/ORB_SLAM3/"
             "master/Vocabulary/ORBvoc.txt.tar.gz")


def run(cmd: str, cwd: str = None, check: bool = True):
    logger.info(f"$ {cmd}")
    result = subprocess.run(
        cmd, shell=True, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True
    )
    if result.stdout:
        for line in result.stdout.splitlines()[-5:]:
            logger.debug(f"  {line}")
    if check and result.returncode != 0:
        logger.error(f"Command failed (exit {result.returncode}): {cmd}")
        sys.exit(result.returncode)
    return result


def check_installation(prefix: str) -> bool:
    """Check if ORB-SLAM3 is already installed."""
    binary = Path(prefix) / "Examples" / "Monocular" / "mono_euroc"
    vocab = Path(prefix) / "Vocabulary" / "ORBvoc.txt"
    ok = binary.exists() and vocab.exists()
    if ok:
        logger.info(f"✓ ORB-SLAM3 found at {prefix}")
    else:
        logger.warning(f"✗ ORB-SLAM3 NOT found at {prefix}")
        if not binary.exists():
            logger.warning(f"  Missing binary: {binary}")
        if not vocab.exists():
            logger.warning(f"  Missing vocabulary: {vocab}")
    return ok


def install_dependencies():
    """Install system dependencies for ORB-SLAM3."""
    logger.info("Installing system dependencies …")
    deps = [
        "build-essential", "cmake", "git",
        "libopencv-dev", "libeigen3-dev", "libglew-dev",
        "libboost-all-dev", "libssl-dev",
        "libpython3-dev", "python3-dev",
    ]
    run(f"sudo apt-get update -qq")
    run(f"sudo apt-get install -y {' '.join(deps)}")


def install_pangolin(build_dir: str):
    """Build and install Pangolin (required by ORB-SLAM3 viewer)."""
    pangolin_dir = Path(build_dir) / "Pangolin"
    if pangolin_dir.exists():
        logger.info("Pangolin already cloned.")
    else:
        run(f"git clone --depth 1 https://github.com/stevenlovegrove/Pangolin.git {pangolin_dir}")

    build_path = pangolin_dir / "build"
    build_path.mkdir(exist_ok=True)
    run("cmake ..", cwd=str(build_path))
    run("make -j$(nproc)", cwd=str(build_path))
    run("sudo make install", cwd=str(build_path))
    logger.info("Pangolin installed.")


def clone_orbslam3(prefix: str):
    """Clone the ORB-SLAM3 repository."""
    if Path(prefix).exists():
        logger.info(f"ORB-SLAM3 directory already exists: {prefix}")
        return
    run(f"git clone {ORBSLAM3_REPO} {prefix}")
    logger.info(f"ORB-SLAM3 cloned to {prefix}")


def build_orbslam3(prefix: str):
    """Build ORB-SLAM3."""
    logger.info("Building ORB-SLAM3 (this takes 5-15 minutes) …")
    build_sh = Path(prefix) / "build.sh"
    if build_sh.exists():
        run(f"chmod +x {build_sh}")
        run(str(build_sh), cwd=prefix)
    else:
        # Manual build
        thirdparty = Path(prefix) / "Thirdparty"
        for lib in ["DBoW2", "g2o", "Sophus"]:
            lib_dir = thirdparty / lib
            build_dir = lib_dir / "build"
            build_dir.mkdir(exist_ok=True)
            run("cmake ..", cwd=str(build_dir))
            run("make -j$(nproc)", cwd=str(build_dir))

        build_dir = Path(prefix) / "build"
        build_dir.mkdir(exist_ok=True)
        run("cmake ..", cwd=str(build_dir))
        run("make -j$(nproc)", cwd=str(build_dir))

    logger.info("ORB-SLAM3 build complete.")


def extract_vocabulary(prefix: str):
    """Extract the ORB vocabulary file."""
    vocab_dir = Path(prefix) / "Vocabulary"
    vocab_file = vocab_dir / "ORBvoc.txt"
    vocab_tar = vocab_dir / "ORBvoc.txt.tar.gz"

    if vocab_file.exists():
        logger.info("Vocabulary already extracted.")
        return

    if vocab_tar.exists():
        run(f"tar -xzf {vocab_tar} -C {vocab_dir}")
    else:
        logger.info("Downloading vocabulary …")
        run(f"wget -q {VOCAB_URL} -O {vocab_tar}")
        run(f"tar -xzf {vocab_tar} -C {vocab_dir}")

    logger.info(f"Vocabulary ready: {vocab_file}")


def main():
    parser = argparse.ArgumentParser(description="ORB-SLAM3 Installer")
    parser.add_argument("--prefix", default="/opt/ORB_SLAM3",
                        help="Installation prefix")
    parser.add_argument("--build-dir", default="/tmp/orbslam3_build",
                        help="Temporary build directory")
    parser.add_argument("--check", action="store_true",
                        help="Only check if ORB-SLAM3 is installed")
    parser.add_argument("--skip-deps", action="store_true",
                        help="Skip system dependency installation")
    parser.add_argument("--skip-pangolin", action="store_true",
                        help="Skip Pangolin installation (no viewer)")
    args = parser.parse_args()

    if args.check:
        ok = check_installation(args.prefix)
        sys.exit(0 if ok else 1)

    logger.info("=" * 60)
    logger.info("  ORB-SLAM3 Automated Installer")
    logger.info(f"  Target: {args.prefix}")
    logger.info("=" * 60)

    if not args.skip_deps:
        install_dependencies()

    if not args.skip_pangolin:
        install_pangolin(args.build_dir)

    clone_orbslam3(args.prefix)
    extract_vocabulary(args.prefix)
    build_orbslam3(args.prefix)

    if check_installation(args.prefix):
        logger.info("=" * 60)
        logger.info("  ORB-SLAM3 installation successful!")
        logger.info(f"  Update configs/config.yaml:")
        logger.info(f"    slam.orbslam3_path: {args.prefix}")
        logger.info(f"    slam.vocabulary_path: {args.prefix}/Vocabulary/ORBvoc.txt")
        logger.info("=" * 60)
    else:
        logger.error("Installation may have failed. Check logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
