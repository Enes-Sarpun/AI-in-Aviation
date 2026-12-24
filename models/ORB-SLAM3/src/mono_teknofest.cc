// TEKNOFEST Görev 2 - monoküler pozisyon kestirimi (ORB-SLAM3 + Adaptif Ön İşleme Katmanı)
//
//   mono_teknofest <ORBvoc.txt> <ayar.yaml> <kare_klasörü | -> [--fps 7.5] [--debug <klasör>]
//
// "-" verilirse kare yolları stdin'den satır satır okunur (canlı kullanım; Python köprüsü).
// Her kare için stdout'a bir satır yazılır, ORB-SLAM3'ün kendi çıktısından "POSE" ile ayrılır:
//   POSE,<sıra>,<durum>,<harita_id>,<x>,<y>,<z>,<kalite>,<clahe>,<su_oranı>
// x,y,z ORB-SLAM3 harita birimindedir; metreye çevirme position_estimator.py'dedir.
//
// Çoklu harita: takip kaybında ORB-SLAM3 (Atlas) yeni harita açar, bilinen bölgeye dönünce
// haritaları birleştirir. harita_id bu geçişleri alıcıya bildirir.
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <System.h>
#include <Map.h>
#include <MapPoint.h>

#include "debug_overlay.hpp"

namespace {

std::string stateName(int s) {
    switch (s) {
        case 1: return "NOT_INITIALIZED";
        case 2: return "OK";
        case 3: return "RECENTLY_LOST";
        case 4: return "LOST";
        default: return "NO_IMAGE";
    }
}

// Takip edilen noktaların çoğunun ait olduğu harita; nokta yoksa -1
long currentMapId(const std::vector<ORB_SLAM3::MapPoint*>& pts) {
    std::map<long, int> votes;
    for (auto* p : pts)
        if (p && !p->isBad() && p->GetMap()) ++votes[static_cast<long>(p->GetMap()->GetId())];
    long best = -1;
    int n = 0;
    for (const auto& v : votes)
        if (v.second > n) { best = v.first; n = v.second; }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Kullanim: " << argv[0]
                  << " <ORBvoc.txt> <ayar.yaml> <kare_klasoru | -> [--fps 7.5] [--debug klasor]\n";
        return 1;
    }
    const std::string source = argv[3];
    double fps = 7.5;
    std::string debugDir;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--fps") fps = std::stod(argv[i + 1]);
        else if (key == "--debug") debugDir = argv[i + 1];
        else { std::cerr << "Bilinmeyen secenek: " << key << "\n"; return 1; }
    }

    std::vector<cv::String> files;
    if (source != "-") {
        cv::glob(source + "/*", files, false);
        std::sort(files.begin(), files.end());
    }

    ORB_SLAM3::System slam(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, false);
    // ORB-SLAM3 kareyi Camera.newWidth'e küçültür; overlay noktaları geri ölçeklenir
    int slamWidth = 0;
    {
        cv::FileStorage fs(argv[2], cv::FileStorage::READ);
        if (!fs["Camera.newWidth"].empty()) fs["Camera.newWidth"] >> slamWidth;
    }
    sahin_gozu::AdaptivePreprocessor pre;

    std::printf("READY\n");
    std::fflush(stdout);

    std::string path;
    for (size_t i = 0;; ++i) {
        if (source == "-") { if (!std::getline(std::cin, path)) break; }
        else { if (i >= files.size()) break; path = files[i]; }

        const cv::Mat frame = cv::imread(path, cv::IMREAD_COLOR);
        int state = 0;
        long mapId = -1;
        Eigen::Vector3f pos = Eigen::Vector3f::Zero();
        sahin_gozu::PreprocessResult r;
        if (!frame.empty()) {
            r = pre.process(frame);
            const Sophus::SE3f Tcw = slam.TrackMonocular(r.gray, i / fps);
            state = slam.GetTrackingState();
            const auto mapPoints = slam.GetTrackedMapPoints();
            if (state == 2) {
                pos = Tcw.inverse().translation();
                mapId = currentMapId(mapPoints);
            }
            if (!debugDir.empty()) {
                const auto keys = slam.GetTrackedKeyPointsUn();
                const float up = slamWidth > 0 ? static_cast<float>(frame.cols) / slamWidth : 1.f;
                std::vector<cv::Point2f> pts;
                for (size_t k = 0; k < keys.size() && k < mapPoints.size(); ++k)
                    if (mapPoints[k]) pts.push_back(keys[k].pt * up);
                char name[32];
                std::snprintf(name, sizeof(name), "/debug_%06zu.jpg", i);
                cv::imwrite(debugDir + name, sahin_gozu::renderOverlay(
                    r, pts, stateName(state), cv::Vec3d(pos.x(), pos.y(), pos.z())));
            }
        }
        std::printf("POSE,%zu,%s,%ld,%.6f,%.6f,%.6f,%.3f,%d,%.3f\n", i, stateName(state).c_str(),
                    mapId, pos.x(), pos.y(), pos.z(), r.quality.score, r.claheApplied ? 1 : 0,
                    r.seaRatio);
        std::fflush(stdout);
    }
    slam.Shutdown();
    return 0;
}
