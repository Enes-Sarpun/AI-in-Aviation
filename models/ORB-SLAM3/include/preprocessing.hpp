// Adaptif Ön İşleme Katmanı (ÖTR 3.2.2, Şekil 2)
// kare -> kalite analizi -> (gerekiyorsa) CLAHE -> deniz maskeleme -> ORB-SLAM3
#pragma once

#include "adaptive_clahe.hpp"
#include "sea_segmentation.hpp"

namespace sahin_gozu {

struct PreprocessResult {
    cv::Mat      gray;               // SLAM'e verilecek kare
    cv::Mat      seaMask;            // boşsa kare su içermiyor
    FrameQuality quality;
    bool         claheApplied = false;
    double       seaRatio = 0;
};

class AdaptivePreprocessor {
public:
    PreprocessResult process(const cv::Mat& frame) {
        PreprocessResult r;
        cv::Mat gray;
        if (frame.channels() == 3) cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        else gray = frame;

        r.quality = analyzeFrame(gray);
        r.claheApplied = clahe_.apply(gray, r.quality, r.gray);
        r.seaMask = segmentSea(frame);
        if (!r.seaMask.empty()) {
            r.seaRatio = static_cast<double>(cv::countNonZero(r.seaMask)) / r.seaMask.total();
            r.gray = flattenSea(r.gray, r.seaMask);
        }
        return r;
    }

private:
    AdaptiveClahe clahe_;
};

}  // namespace sahin_gozu
