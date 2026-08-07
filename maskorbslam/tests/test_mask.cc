// Functional test for maskorbslam's ORBextractor mask filtering.
#include "ORBextractor.h"
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace ORB_SLAM3;

static int countInside(const std::vector<cv::KeyPoint> &kps, const cv::Mat &mask)
{
    int n = 0;
    for (const auto &k : kps)
    {
        int x = cvRound(k.pt.x), y = cvRound(k.pt.y);
        if (x >= 0 && y >= 0 && x < mask.cols && y < mask.rows && mask.at<uchar>(y, x))
            n++;
    }
    return n;
}

int main()
{
    cv::Mat img(480, 640, CV_8UC1);
    cv::RNG rng(42);
    rng.fill(img, cv::RNG::UNIFORM, 0, 255);
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.8);

    cv::Mat mask = cv::Mat::zeros(img.size(), CV_8UC1);
    cv::rectangle(mask, cv::Rect(200, 150, 240, 180), 255, -1);

    ORBextractor ext(1000, 1.2f, 8, 20, 7);

    std::vector<cv::KeyPoint> kps1, kps2, kps3;
    cv::Mat d1, d2, d3;
    std::vector<int> lap1 = {0, 0}, lap2 = {0, 0}, lap3 = {0, 0};

    ext(img, cv::Mat(), kps1, d1, lap1);           // no mask
    ext(img, mask, kps2, d2, lap2);                // mask via argument
    ext.SetMask(mask);
    ext(img, cv::Mat(), kps3, d3, lap3);           // mask via SetMask

    int in1 = countInside(kps1, mask), in2 = countInside(kps2, mask), in3 = countInside(kps3, mask);
    std::cout << "no-mask : " << kps1.size() << " kps, " << in1 << " inside hand region\n";
    std::cout << "arg-mask: " << kps2.size() << " kps, " << in2 << " inside hand region\n";
    std::cout << "set-mask: " << kps3.size() << " kps, " << in3 << " inside hand region\n";
    std::cout << "descriptor rows match: " << (d2.rows == (int)kps2.size() ? "yes" : "NO") << "\n";

    bool ok = in1 > 0 && in2 == 0 && in3 == 0 && kps2.size() < kps1.size()
              && d2.rows == (int)kps2.size() && d3.rows == (int)kps3.size();
    std::cout << (ok ? "MASK_TEST_PASS" : "MASK_TEST_FAIL") << std::endl;
    return ok ? 0 : 1;
}
