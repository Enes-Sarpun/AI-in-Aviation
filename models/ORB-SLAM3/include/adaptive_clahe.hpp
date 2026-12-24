// Adaptif CLAHE (ÖTR 4.2)
// CLAHE yalnızca kalite analizinin düşük kontrastlı bulduğu karelere uygulanır; diğer
// kareler ham haliyle geçer. Uygulandığında şiddeti (clip limit) kalite skoruna bağlıdır.
#pragma once

#include "frame_quality.hpp"

namespace sahin_gozu {

struct ClaheParams {
    double minClip = 1.5;            // skor 1'e yakınken
    double maxClip = 4.0;            // skor 0'a yakınken
    cv::Size grid  = cv::Size(8, 8);
};

class AdaptiveClahe {
public:
    explicit AdaptiveClahe(const ClaheParams& p = ClaheParams())
        : p_(p), clahe_(cv::createCLAHE(p.minClip, p.grid)) {}

    // Dönüş: CLAHE uygulandıysa true. Uygulanmadıysa out, girdiyle aynı veriyi paylaşır.
    bool apply(const cv::Mat& gray, const FrameQuality& q, cv::Mat& out) {
        if (!q.lowContrast) {
            out = gray;
            return false;
        }
        clahe_->setClipLimit(p_.minClip + (1.0 - q.score) * (p_.maxClip - p_.minClip));
        clahe_->apply(gray, out);
        return true;
    }

private:
    ClaheParams p_;
    cv::Ptr<cv::CLAHE> clahe_;
};

}  // namespace sahin_gozu
