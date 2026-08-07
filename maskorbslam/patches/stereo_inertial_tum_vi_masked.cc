/**
* maskorbslam: ORB-SLAM3 Stereo-Inertial (TUM-VI layout) with per-frame hand
* exclusion masks, following HaWoR's hand-masked egocentric SLAM strategy.
*
* Based on Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc of ORB-SLAM3
* (GPLv3, Copyright (C) 2017-2021 Carlos Campos, Richard Elvira,
* Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
* University of Zaragoza; 2014-2016 Raúl Mur-Artal et al.).
* This file is distributed under the same GPLv3 terms.
*
* Differences from the stock example:
*   - headless (no Pangolin viewer thread),
*   - single sequence only,
*   - two extra arguments: mask folders for cam0/cam1. For every frame
*     timestamp <ts>, <mask_folder>/<ts>.png (CV_8UC1, nonzero = hand) is
*     loaded and applied to ORB extraction via System::SetStereoMasks().
*     Missing mask files disable masking for that frame.
*
* Usage:
*   stereo_inertial_tum_vi_masked vocab settings cam0_dir cam1_dir
*       timestamps.txt imu.txt mask0_dir mask1_dir (trajectory_file_name)
*/

#include<iostream>
#include<algorithm>
#include<fstream>
#include<chrono>
#include <ctime>
#include <sstream>

#include<opencv2/core/core.hpp>
#include<opencv2/imgcodecs.hpp>

#include<System.h>
#include "ImuTypes.h"

using namespace std;

void LoadImagesTUMVI(const string &strPathLeft, const string &strPathRight, const string &strPathTimes,
                vector<string> &vstrImageLeft, vector<string> &vstrImageRight,
                vector<string> &vstrTimeNames, vector<double> &vTimeStamps);

void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps, vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro);

int main(int argc, char **argv)
{
    if(argc < 9)
    {
        cerr << endl << "Usage: ./stereo_inertial_tum_vi_masked path_to_vocabulary path_to_settings "
                        "path_to_image_folder_1 path_to_image_folder_2 path_to_times_file path_to_imu_data "
                        "path_to_mask_folder_1 path_to_mask_folder_2 (trajectory_file_name)" << endl;
        return 1;
    }

    const bool bFileName = (argc == 10);
    string file_name;
    if (bFileName)
        file_name = string(argv[argc-1]);

    const string maskDirLeft = string(argv[7]);
    const string maskDirRight = string(argv[8]);

    vector<string> vstrImageLeft, vstrImageRight, vstrTimeNames;
    vector<double> vTimestampsCam;
    vector<cv::Point3f> vAcc, vGyro;
    vector<double> vTimestampsImu;

    cout << "Loading images..." << endl;
    LoadImagesTUMVI(string(argv[3]), string(argv[4]), string(argv[5]),
                    vstrImageLeft, vstrImageRight, vstrTimeNames, vTimestampsCam);
    cout << "Total images: " << vstrImageLeft.size() << endl;

    cout << "Loading IMU..." << endl;
    LoadIMU(string(argv[6]), vTimestampsImu, vAcc, vGyro);
    cout << "Total IMU meas: " << vTimestampsImu.size() << endl;

    const int nImages = vstrImageLeft.size();
    const int nImu = vTimestampsImu.size();
    if(nImages<=0 || nImu<=0)
    {
        cerr << "ERROR: Failed to load images or IMU" << endl;
        return 1;
    }

    // Find first imu to be considered, supposing imu measurements start first
    int first_imu = 0;
    while(vTimestampsImu[first_imu]<=vTimestampsCam[0])
        first_imu++;
    first_imu--;

    cout.precision(17);

    // Headless: no viewer.
    ORB_SLAM3::System SLAM(argv[1],argv[2],ORB_SLAM3::System::IMU_STEREO, false, 0, file_name);
    float imageScale = SLAM.GetImageScale();

    int nMasked = 0;
    cv::Mat imLeft, imRight, maskLeft, maskRight;
    vector<ORB_SLAM3::IMU::Point> vImuMeas;
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));

    for(int ni=0; ni<nImages; ni++)
    {
        imLeft = cv::imread(vstrImageLeft[ni],cv::IMREAD_GRAYSCALE);
        imRight = cv::imread(vstrImageRight[ni],cv::IMREAD_GRAYSCALE);
        if(imLeft.empty() || imRight.empty())
        {
            cerr << endl << "Failed to load image at: " << vstrImageLeft[ni] << endl;
            return 1;
        }

        // Per-frame hand masks named after the frame timestamp. Missing
        // files yield empty mats, i.e. no masking for that frame.
        maskLeft = cv::imread(maskDirLeft + "/" + vstrTimeNames[ni] + ".png", cv::IMREAD_GRAYSCALE);
        maskRight = cv::imread(maskDirRight + "/" + vstrTimeNames[ni] + ".png", cv::IMREAD_GRAYSCALE);
        if(!maskLeft.empty() || !maskRight.empty())
            nMasked++;

        if(imageScale != 1.f)
        {
            int width = imLeft.cols * imageScale;
            int height = imLeft.rows * imageScale;
            cv::resize(imLeft, imLeft, cv::Size(width, height));
            cv::resize(imRight, imRight, cv::Size(width, height));
            if(!maskLeft.empty())
                cv::resize(maskLeft, maskLeft, cv::Size(width, height), 0, 0, cv::INTER_NEAREST);
            if(!maskRight.empty())
                cv::resize(maskRight, maskRight, cv::Size(width, height), 0, 0, cv::INTER_NEAREST);
        }

        clahe->apply(imLeft,imLeft);
        clahe->apply(imRight,imRight);

        double tframe = vTimestampsCam[ni];

        vImuMeas.clear();
        if(ni>0)
        {
            while(vTimestampsImu[first_imu]<=vTimestampsCam[ni])
            {
                vImuMeas.push_back(ORB_SLAM3::IMU::Point(vAcc[first_imu].x,vAcc[first_imu].y,vAcc[first_imu].z,
                                                         vGyro[first_imu].x,vGyro[first_imu].y,vGyro[first_imu].z,
                                                         vTimestampsImu[first_imu]));
                first_imu++;
            }
        }

        SLAM.SetStereoMasks(maskLeft, maskRight);
        SLAM.TrackStereo(imLeft,imRight,tframe,vImuMeas);
    }

    SLAM.Shutdown();
    cout << "Frames with hand masks: " << nMasked << " / " << nImages << endl;

    if (bFileName)
    {
        const string kf_file =  "kf_" + string(argv[argc-1]) + ".txt";
        const string f_file =  "f_" + string(argv[argc-1]) + ".txt";
        SLAM.SaveTrajectoryEuRoC(f_file);
        SLAM.SaveKeyFrameTrajectoryEuRoC(kf_file);
    }
    else
    {
        SLAM.SaveTrajectoryEuRoC("CameraTrajectory.txt");
        SLAM.SaveKeyFrameTrajectoryEuRoC("KeyFrameTrajectory.txt");
    }

    return 0;
}

void LoadImagesTUMVI(const string &strPathLeft, const string &strPathRight, const string &strPathTimes,
                vector<string> &vstrImageLeft, vector<string> &vstrImageRight,
                vector<string> &vstrTimeNames, vector<double> &vTimeStamps)
{
    ifstream fTimes;
    fTimes.open(strPathTimes.c_str());
    vTimeStamps.reserve(5000);
    vstrImageLeft.reserve(5000);
    vstrImageRight.reserve(5000);
    vstrTimeNames.reserve(5000);
    while(!fTimes.eof())
    {
        string s;
        getline(fTimes,s);
        if(!s.empty())
        {
            if (s[0] == '#')
                continue;

            int pos = s.find(' ');
            string item = s.substr(0, pos);

            vstrImageLeft.push_back(strPathLeft + "/" + item + ".png");
            vstrImageRight.push_back(strPathRight + "/" + item + ".png");
            vstrTimeNames.push_back(item);

            double t = stod(item);
            vTimeStamps.push_back(t/1e9);
        }
    }
}

void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps, vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro)
{
    ifstream fImu;
    fImu.open(strImuPath.c_str());
    vTimeStamps.reserve(5000);
    vAcc.reserve(5000);
    vGyro.reserve(5000);

    while(!fImu.eof())
    {
        string s;
        getline(fImu,s);
        if (s[0] == '#')
            continue;

        if(!s.empty())
        {
            string item;
            size_t pos = 0;
            double data[7];
            int count = 0;
            while ((pos = s.find(',')) != string::npos) {
                item = s.substr(0, pos);
                data[count++] = stod(item);
                s.erase(0, pos + 1);
            }
            item = s.substr(0, pos);
            data[6] = stod(item);

            vTimeStamps.push_back(data[0]/1e9);
            vAcc.push_back(cv::Point3f(data[4],data[5],data[6]));
            vGyro.push_back(cv::Point3f(data[1],data[2],data[3]));
        }
    }
}
