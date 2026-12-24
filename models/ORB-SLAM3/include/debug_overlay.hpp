// Debug Overlay Render (ÖTR 3.2.2): geliştirme sırasında sistemin ne gördüğünü çizer.
#pragma once

#include <cstdio>
#include <string>
#include <vector>
#include "preprocessing.hpp"

namespace sahin_gozu {

inline cv::Mat renderOverlay(const PreprocessResult& r, const std::vector<cv::Point2f>& points,
                             const std::string& state, const cv::Vec3d& position) {
    cv::Mat vis;
    cv::cvtColor(r.gray, vis, cv::COLOR_GRAY2BGR);
    if (!r.seaMask.empty()) {
        cv::Mat tint(vis.size(), vis.type(), cv::Scalar(200, 120, 0)), blended;
        cv::addWeighted(vis, 0.6, tint, 0.4, 0, blended);
        blended.copyTo(vis, r.seaMask);
    }
    const double k = std::max(1.0, vis.cols / 960.0);
    for (const auto& p : points)
        cv::circle(vis, p, cvRound(2 * k), cv::Scalar(0, 255, 0), -1, cv::LINE_AA);

    char lines[4][128];
    std::snprintf(lines[0], 128, "Durum: %s | nokta: %zu", state.c_str(), points.size());
    std::snprintf(lines[1], 128, "Kalite: %.2f (ort %.0f, std %.0f, lap %.0f)", r.quality.score,
                  r.quality.mean, r.quality.stddev, r.quality.laplacianVar);
    std::snprintf(lines[2], 128, "CLAHE: %s | su: %%%.0f", r.claheApplied ? "acik" : "kapali",
                  100 * r.seaRatio);
    std::snprintf(lines[3], 128, "x %.3f  y %.3f  z %.3f", position[0], position[1], position[2]);
    cv::rectangle(vis, cv::Rect(0, 0, cvRound(470 * k), cvRound(96 * k)), cv::Scalar(30, 30, 30), -1);
    for (int i = 0; i < 4; ++i)
        cv::putText(vis, lines[i], cv::Point(cvRound(8 * k), cvRound((20 + 22 * i) * k)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5 * k, cv::Scalar(255, 255, 255),
                    cvRound(k), cv::LINE_AA);
    return vis;
}

}  // namespace sahin_gozu
