#!/usr/bin/env bash
# ORB-SLAM3 ve bağımlılıklarını kurar, ardından mono_teknofest'i derler. Ubuntu 22.04 / 24.04.
# Kullanım: bash scripts/setup.sh        (iş parçacığı sayısı: JOBS=8 bash scripts/setup.sh)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
JOBS="${JOBS:-4}"
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
ORB_COMMIT=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4

$SUDO apt-get update
$SUDO apt-get install -y git cmake g++ libopencv-dev libeigen3-dev libboost-serialization-dev \
  libssl-dev libepoxy-dev libglew-dev libgl1-mesa-dev
mkdir -p "$TP"; cd "$TP"

if [ ! -d Pangolin ]; then
  git clone --depth 1 -b v0.8 https://github.com/stevenlovegrove/Pangolin
fi
cmake -S Pangolin -B Pangolin/build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF \
  -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_FFMPEG=OFF \
  -DCMAKE_CXX_FLAGS="-Wno-error -include cstdint"
cmake --build Pangolin/build -j"$JOBS"
$SUDO cmake --install Pangolin/build
$SUDO ldconfig

if [ ! -d ORB_SLAM3 ]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3
  git -C ORB_SLAM3 checkout -q "$ORB_COMMIT"
fi
cd ORB_SLAM3
# Pangolin 0.8 C++14 ister. -march=native hepsinden kaldırılır: kütüphaneler farklı
# bayraklarla derlenirse Eigen bellek hizası uyuşmaz ve program ilk haritada çöker.
sed -i 's/-std=c++11/-std=c++14/; s/-march=native//g' \
  CMakeLists.txt Thirdparty/DBoW2/CMakeLists.txt Thirdparty/g2o/CMakeLists.txt
for lib in DBoW2 g2o Sophus; do
  cmake -S Thirdparty/$lib -B Thirdparty/$lib/build -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF
  [ "$lib" = Sophus ] || cmake --build Thirdparty/$lib/build -j"$JOBS"   # Sophus yalnızca başlık
done
[ -f Vocabulary/ORBvoc.txt ] || tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$JOBS" --target ORB_SLAM3

cd "$ROOT"
cmake -S . -B build
cmake --build build -j"$JOBS"
ctest --test-dir build --output-on-failure
echo "[OK] Hazır: $ROOT/build/mono_teknofest"
