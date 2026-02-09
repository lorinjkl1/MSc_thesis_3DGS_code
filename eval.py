#
# Copyright (C) 2025, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import subprocess
import os
import sys
import time
import select
import json
import numpy as np
import cv2
import signal
import psutil


def quat_to_rotmat(q):
    #quat to rotmat with different quaternion convention
    qx,qy,qz,qw = q
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1-2*(qx*qx+qy*qy)]])



if __name__ == "__main__":

    SKIP_TRAIN = True
    SKIP_EVAL = False

    saves_folder = "ros_saves_final/"
    TUM_folder = "rosbags/TUM_ros2_bags/"
    Our_folder = "rosbags/Our_ros2_bags/"



#defaults:
#"--pyr_levels=2",
#"--min_displacement=0.03",
#"--sh_degree=3",
#"--lr_poses=0.0001",
#"--lr_exposure=0.0005",
#"--position_lr_init=0.00005",
#"--position_lr_decay=0.99998",
#"--feature_lr=0.005",
#"--opacity_lr=0.1",
#"--scaling_lr=0.01",
#"--rotation_lr=0.002",
#"--lambda_dssim=0.2",
#"--num_iterations=30",
#"--depth_loss_weight_init=0.01",
#"--depth_loss_weight_decay=0.9",
#"--use_last_frame_proba=0.2",
#"--num_kpts=6144",
#"--match_max_error=0.002",
#"--fundmat_samples=2000",
#"--min_num_inliers=100",
#"--num_keyframes_miniba_bootstrap=8",
#"--num_pts_miniba_bootstrap=2000",
#"--iters_miniba_bootstrap=200",
#"--num_prev_keyframes_miniba_incr=6",
#"--num_prev_keyframes_check=20",
#"--pnpransac_samples=2000",
#"--num_pts_miniba_incr=2000",
#"--iters_miniba_incr=20",
#"--init_proba_scaler=2",
#"--max_active_keyframes=200",




#best guesses:  
#   --pyr_levels=2 #default
#   --min_displacement=0.03 #default
#   --sh_degree=3 #default
#   --lr_poses=0.0005
#   --lr_exposure=0.0005 #default
#   --position_lr_init=0.0005  # (?) maybe this is not as good when poses lr is high
#   --position_lr_decay=0.999995   #Check decay with init values
#   --feature_lr=0.05
#   --opacity_lr=0.04
#   --scaling_lr=0.008 # lower is mainly better for poses!
#   --rotation_lr=0.002 #default
#   --lambda_dssim=0.05
#   --num_iterations=10
#   --depth_loss_weight_init=0.2  #lower(0.0001) = slightly better for camer pose, higher (0.1) = better for images
#   --depth_loss_weight_decay=0.95 #Check decay with init values
#   --use_last_frame_proba=0.3
#   --num_kpts=8192 
#   --match_max_error=0.002 #default
#   --fundmat_samples=2000 #default
#   --min_num_inliers=50 
#   --num_keyframes_miniba_bootstrap=6
#   --num_pts_miniba_bootstrap=2000 #default
#   --iters_miniba_bootstrap=900 
#   --num_prev_keyframes_miniba_incr=8
#   --num_prev_keyframes_check=60
#   --pnpransac_samples=3000
#   --num_pts_miniba_incr=7000
#   --iters_miniba_incr=25
#   --init_proba_scaler=1 # for robocoop better higher... for TUM better lower
#   --max_active_keyframes=400








    hyper_params = [

                        # best average
                        "--lr_poses=0.0005001 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        # best robocoop
                        #"--lr_poses=0.0005006 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.9 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        # best TUM
                        #"--lr_poses=0.0005015 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=60 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        # original defaults
                        "--sh_degree=3",



                        #NEWEST TESTS
#                        "--use_last_frame_proba=0.4",
#                        "--use_last_frame_proba=0.5",
#                        "--fundmat_samples=800",
#                        "--fundmat_samples=500",
#                        "--lambda_dssim=0.1",
#                        "--lambda_dssim=0.02",
#                        "--lambda_dssim=0.01",
#                        "--lambda_dssim=0.02",
#                        "--min_num_inliers=30",
#                        "--min_num_inliers=80",
#                        "--position_lr_init=0.005",
#                        "--lambda_dssim=0.01",
#                        "--use_last_frame_proba=0.3",
#                        "--num_kpts=12288",

                        # good: 
                        #"--lr_poses=0.0005002 --position_lr_init=0.0005 --position_lr_decay=0.99999 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",                        
                        #"--lr_poses=0.0005003 --position_lr_init=0.0001 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005004 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.01 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005005 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.1 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005008 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=15 --depth_loss_weight_init=0.1 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005009 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.1 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=10 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005011 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.4 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005012 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.1 --depth_loss_weight_decay=0.98 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005013 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.98 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005014 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=12 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #"--lr_poses=0.0005017 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.3 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400 --fundmat_samples=1000",
                        #almost FAVORITE:
                        #"--lr_poses=0.0005016 --position_lr_init=0.0005 --position_lr_decay=0.999995 --feature_lr=0.05 --opacity_lr=0.04 --scaling_lr=0.008 --lambda_dssim=0.05 --num_iterations=10 --depth_loss_weight_init=0.2 --depth_loss_weight_decay=0.95 --use_last_frame_proba=0.35 --num_kpts=8192 --min_num_inliers=50 --num_keyframes_miniba_bootstrap=6 --iters_miniba_bootstrap=900 --num_prev_keyframes_miniba_incr=8 --num_prev_keyframes_check=60 --pnpransac_samples=3000 --num_pts_miniba_incr=7000 --iters_miniba_incr=25 --init_proba_scaler=1 --max_active_keyframes=400",
                        #old best guess:
                        #"--lr_poses=0.005 --feature_lr=0.05 --opacity_lr=0.01 --scaling_lr=0.02 --lambda_dssim=0.6 --num_iterations=20 --depth_loss_weight_init=0.01 --num_keyframes_miniba_bootstrap=12 --iters_miniba_bootstrap=500 --num_prev_keyframes_miniba_incr=10 --num_prev_keyframes_check=60 --pnpransac_samples=5000 --num_pts_miniba_incr=7000 --iters_miniba_incr=30 --init_proba_scaler=1",


                        #default values:
                        #"--sh_degree=3",
                        #"--pyr_levels=2",
                        #"--lr_poses=0.0001",
                        #"--lr_exposure=0.0005",
                        #"--lambda_dssim=0.2",
                        #"--position_lr_init=0.00005",
                        #"--position_lr_decay=0.99998",
                        #"--feature_lr=0.005",
                        #"--opacity_lr=0.1",
                        #"--scaling_lr=0.01",
                        #"--rotation_lr=0.002",
                        #"--lambda_dssim=0.2",
                        #"--num_iterations=30",
                        #"--depth_loss_weight_init=0.01",
                        #"--depth_loss_weight_decay=0.9",
                        #"--use_last_frame_proba=0.2",
                        #"--num_kpts=6144",
                        #"--match_max_error=0.002",
                        #"--fundmat_samples=2000",
                        #"--min_num_inliers=100",
                        #"--num_keyframes_miniba_bootstrap=8",
                        #"--num_pts_miniba_bootstrap=2000",
                        #"--iters_miniba_bootstrap=200",
                        #"--num_prev_keyframes_miniba_incr=6",
                        #"--num_prev_keyframes_check=20",
                        #"--pnpransac_samples=2000",
                        #"--num_pts_miniba_incr=2000",
                        #"--iters_miniba_incr=20",
                        #"--init_proba_scaler=2",
                        #"--max_active_keyframes=200"

#
#                        #investigating:
#                        "--depth_loss_weight_init=0.05",
#                        "--depth_loss_weight_init=0.2",
#                        "--depth_loss_weight_init=0.4",
#
#                        "--feature_lr=0.1",
#                        "--iters_miniba_incr=15",
#                        "--iters_miniba_incr=25",
#                        "--iters_miniba_incr=40",
#
#                        "--lambda_dssim=0.4",
#                        "--lambda_dssim=0.9",
#
#                        "--depth_loss_weight_decay=0.96",
#                        "--depth_loss_weight_decay=0.8",
#
#                        "--use_last_frame_proba=0.35",
#                        "--use_last_frame_proba=0.1",
#
#                        "--num_keyframes_miniba_bootstrap=10",
#                        "--num_prev_keyframes_miniba_incr=8",
#                        "--num_prev_keyframes_check=50",
#                        "--pnpransac_samples=1000",
#
#                        "--num_pts_miniba_incr=9000",
#                        "--init_proba_scaler=3",
#                        "--max_active_keyframes=400",
#                        "--max_active_keyframes=100",
#
#                        "--min_displacement=0.01",
#                        "--min_displacement=0.1",
#                        "--lr_exposure=0.001",
#                        "--lr_exposure=0.0001",
#
#                        "--position_lr_decay=0.9999",
#                        "--position_lr_decay=0.999995",
#
#                        "--num_kpts=4096",
#                        "--num_kpts=8192",
#
#                        "--match_max_error=0.001",
#                        "--match_max_error=0.01",
#
#                        "--fundmat_samples=1000",
#                        "--fundmat_samples=4000",
#                        "--min_num_inliers=200",
#                        "--min_num_inliers=50",
#                        "--num_pts_miniba_bootstrap=1000",
#                        "--num_pts_miniba_bootstrap=4000",
#
#
#                        #SECOND RUN:
#                        "--opacity_lr=0.01 --num_iterations=15 --iters_miniba_bootstrap=500 --lr_poses=0.005 --num_pts_miniba_incr=7000 --num_prev_keyframes_miniba_incr=12 --num_prev_keyframes_check=40 --iters_miniba_incr=30 --lambda_dssim=0.6",
#
#                        "--num_iterations=10",
#                        "--num_iterations=15",
#
#                        #test combinations
#                        "--opacity_lr=0.01 --iters_miniba_bootstrap=500 --num_prev_keyframes_check=40 --lr_poses=0.001 --num_prev_keyframes_miniba_incr=12 --num_iterations=20",
#
#                        #initial ba
#                        "--num_keyframes_miniba_bootstrap=6",
#                        "--num_keyframes_miniba_bootstrap=12",
#                        "--iters_miniba_bootstrap=300",
#                        "--iters_miniba_bootstrap=700",
#                        "--iters_miniba_bootstrap=900",
#                        "--iters_miniba_bootstrap=1200",
#
#                        # ba
#                        "--num_prev_keyframes_miniba_incr=10",
#                        "--num_prev_keyframes_miniba_incr=16 --num_prev_keyframes_check=30",
#                        "--num_prev_keyframes_miniba_incr=20 --num_prev_keyframes_check=40",
#                        "--num_prev_keyframes_check=30",
#                        "--num_prev_keyframes_check=60",
#                        "--num_prev_keyframes_check=80",
#                        "--pnpransac_samples=3000",
#                        "--num_pts_miniba_incr=3000",###
#                        "--num_pts_miniba_incr=7000",
#                        "--iters_miniba_incr=30",
#
#                        #learning rates
#                        "--lr_poses=0.01",
#                        "--lr_poses=0.005",
#                        "--lr_poses=0.0005",
#                        "--opacity_lr=0.05",
#                        "--opacity_lr=0.005", 
#                        "--opacity_lr=0.001",
#                        "--scaling_lr=0.02",
#                        "--scaling_lr=0.005",
#                        #loss weights
#                        "--depth_loss_weight_init=0.001",
#
#
#                        #FIRST RUN: 
#                        "--sh_degree=1",
#                        "--pyr_levels=3",
#                        "--pyr_levels=1",
#                        "--num_iterations=50",
#                        "--num_iterations=20",
#                        "--enable_reboot",
#
#                        #initial ba
#                        "--num_keyframes_miniba_bootstrap=16",
#                        "--iters_miniba_bootstrap=500",
#
#                        # ba
#                        "--num_prev_keyframes_miniba_incr=12",
#                        "--num_prev_keyframes_check=40",
#                        
#                        #test from below
#                        "--num_pts_miniba_incr=5000 --position_lr_init=0.000005 --feature_lr=0.05 --lambda_dssim=0.05",
#
#                        "--pnpransac_samples=5000",
#                        "--num_pts_miniba_incr=5000",###
#                        "--iters_miniba_incr=50",
#
#                        #add gaus
#                        "--init_proba_scaler=4",
#                        "--init_proba_scaler=1",
#                        "--init_proba_scaler=0.5",
#
#                        #learning rates
#                        "--lr_poses=0.001",
#                        "--lr_poses=0.00001",
#                        "--position_lr_init=0.0005",
#                        "--position_lr_init=0.000005", ###
#                        "--feature_lr=0.05", #####
#                        "--feature_lr=0.0005",
#                        "--opacity_lr=0.5",
#                        "--opacity_lr=0.01", 
#                        "--scaling_lr=0.1",
#                        "--scaling_lr=0.001",
#                        "--rotation_lr=0.02",
#                        "--rotation_lr=0.0002",
#
#                        #loss weights
#                        "--lambda_dssim=0.6",
#                        "--lambda_dssim=0.05", #####
#                        "--depth_loss_weight_init=0.1",
#                        "--depth_loss_weight_init=0.0001",

                    ]
    
    datasets =  [
                "rgbd_dataset_freiburg3_teddy",
                "rgbd_dataset_freiburg2_desk",
                "rgbd_dataset_freiburg3_long_office_household",
                "rgbd_dataset_freiburg1_room",
                "rgbd_dataset_freiburg1_teddy",
                "rgbd_dataset_freiburg2_dishes",
                "rgbd_dataset_freiburg2_flowerbouquet",
                "rgbd_dataset_freiburg2_metallic_sphere",
                "rosbag2_bfh_entrance_into_lab",
                "rosbag2_bfh_outside_inside",
                "rosbag2_workshop",
                "rosbag2_bfh_5",
                "rosbag2_bfh_outside_long",
                "rosbag2_teclab",

                #initial tests:
                "rgbd_dataset_freiburg1_plant",
                "rosbag2_robocoop",
                ]
    models=[]
    


    for param in hyper_params:

        models.append("test" +param)
        if param == '':
            models[-1] = models[-1].removesuffix('_')
        
        if not SKIP_TRAIN:

            for dataset in datasets:
                name = models[-1] +'_' + dataset
                name = name.replace(' ','')
                name = name.replace('--','-')
                name = name.replace('=','_')
                name = name.replace('.','_')

                TUM_FLAG = "dataset" in name
                if len(name) >=100:
                    name = name[:80] + name[-20:]

                print(name)
                #print(TUM_FLAG)

                #start 3DGS model with hyperparameters
                if TUM_FLAG:
                    cmd = ["python3", "ROS_train_node.py", "-s", "hallo://link", "--downsampling=1.0", "--viewer_mode=none", "--TUM_Flag=1"]
                    for para in param.split(" "):
                        cmd.append(para)
                else:
                    cmd = ["python3", "ROS_train_node.py", "-s", "hallo://link", "--downsampling=1.0", "--viewer_mode=none"]
                    for para in param.split(" "):
                        cmd.append(para)
                
                print("starting model init")
                #train_process = subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,text=True,bufsize=1)       
                train_process = subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE,stderr=subprocess.STDOUT, universal_newlines=True)                   
                # wait for 3DGS jit
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 200):
                        print("!! timeout !!")
                        break
                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__finished_init__" in line:
                            break
                    else:
                        time.sleep(0.2)


                
                #start kalman process
                if TUM_FLAG:
                    cmd = ["ros2", "run", "gaus_splat_slam_cpp", "pose_estimator_TUM"]
                else:
                    cmd = ["ros2", "run", "gaus_splat_slam_cpp", "pose_estimator"]
                print("starting kalman")
                kalman_process = subprocess.Popen(cmd, shell=False, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

                time.sleep(10)

                
                #start rosbag process -> train model
                if TUM_FLAG:
                    cmd = ["ros2", "bag", "play", f"{TUM_folder}{dataset}/{dataset}.db3", "-r", "0.2"]
                else:
                    cmd = ["ros2", "bag", "play", "-i", f"{Our_folder}{dataset}/"]
                    print(cmd)
                    
                print("starting training")
                rosbag_process = subprocess.Popen(cmd, shell=False, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                

                start = time.perf_counter()
                while True:

                    if(time.perf_counter() - start >= 720):
                        rosbag_process.terminate()
                        print("!! timeout !!")
                        break

                    if not rosbag_process.poll() is None:
                        print("rosbag finished")
                        break

                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    #if not kalman_process.poll() is None:
                    #    print("Kalman PROCESS DIED")
                    #    break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                    else:
                        time.sleep(0.2)


                time.sleep(1)
                print("saving model")
                #save model
                #cmd = ["ros2", "topic", "pub", "/save_model", "std_msgs/msg/String", f"\'data: {name}\'", "-1"]
                cmd = f"ros2 topic pub /save_model std_msgs/msg/String \'data: {name}\' -1"
                save_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 240):
                        print("!! timeout !!")
                        break

                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__model_saved__" in line:
                            break
                    else:
                        time.sleep(0.2)

                #do finetuning
                #cmd = ["ros2", "topic", "pub", "/global_optimisation_epochs", "std_msgs/msg/Int32", "\'data: 30\'", "-1"]
                cmd = f"ros2 topic pub /global_optimisation_epochs std_msgs/msg/Int32 \'data: 40\' -1"
                print("finetune")
                finetune_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                
                # wait for 3DGS finetuning
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 720):
                        print("!! timeout !!")
                        break
                    if not train_process.poll() is None:
                        print("PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__finetune_finished__" in line:
                            break
                    else:
                        time.sleep(0.2)
                    

                time.sleep(5)

                #save model
                #cmd = ["ros2", "topic", "pub", "/save_model", "std_msgs/msg/String", f"\'data: ft_{name}\'", "-1"]
                cmd = f"ros2 topic pub /save_model std_msgs/msg/String \'data: ft_{name}\' -1"
                print("saving model 2")
                save2_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 240):
                        print("!! timeout !!")
                        break

                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__model_saved__" in line:
                            break
                    else:
                        time.sleep(0.2)



                #do finetuning2
                #cmd = ["ros2", "topic", "pub", "/global_optimisation_epochs", "std_msgs/msg/Int32", "\'data: 30\'", "-1"]
                cmd = f"ros2 topic pub /global_optimisation_epochs std_msgs/msg/Int32 \'data: 40\' -1"
                print("finetune")
                finetune_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                
                # wait for 3DGS finetuning
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 720):
                        print("!! timeout !!")
                        break
                    if not train_process.poll() is None:
                        print("PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__finetune_finished__" in line:
                            break
                    else:
                        time.sleep(0.2)
                    

                time.sleep(5)


                #save model3
                #cmd = ["ros2", "topic", "pub", "/save_model", "std_msgs/msg/String", f"\'data: ft_{name}\'", "-1"]
                cmd = f"ros2 topic pub /save_model std_msgs/msg/String \'data: ft2_{name}\' -1"
                print("saving model 3")
                save2_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 240):
                        print("!! timeout !!")
                        break

                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__model_saved__" in line:
                            break
                    else:
                        time.sleep(0.2)




                #do finetuning3
                #cmd = ["ros2", "topic", "pub", "/global_optimisation_epochs", "std_msgs/msg/Int32", "\'data: 30\'", "-1"]
                cmd = f"ros2 topic pub /global_optimisation_epochs std_msgs/msg/Int32 \'data: 40\' -1"
                print("finetune")
                finetune_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                
                # wait for 3DGS finetuning
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 720):
                        print("!! timeout !!")
                        break
                    if not train_process.poll() is None:
                        print("PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__finetune_finished__" in line:
                            break
                    else:
                        time.sleep(0.2)
                    

                time.sleep(5)


                #save model4
                #cmd = ["ros2", "topic", "pub", "/save_model", "std_msgs/msg/String", f"\'data: ft_{name}\'", "-1"]
                cmd = f"ros2 topic pub /save_model std_msgs/msg/String \'data: ft3_{name}\' -1"
                print("saving model 4")
                save2_process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                start = time.perf_counter()
                while True:
                    if(time.perf_counter() - start >= 240):
                        print("!! timeout !!")
                        break

                    if not train_process.poll() is None:
                        print("Gaussian training PROCESS DIED")
                        break

                    ready, _, _=select.select([train_process.stdout],[],[],1)
                    if ready:
                        line = train_process.stdout.readline()
                        print(line.replace('\n',''))
                        if "__model_saved__" in line:
                            break
                    else:
                        time.sleep(0.2)


                time.sleep(5)
                train_process.terminate()
                kalman_process.terminate()
                rosbag_process.terminate()
                save_process.terminate()
                finetune_process.terminate()
                save2_process.terminate()
                #kalman_process.send_signal(signal.CTRL_C_EVENT)

                train_process.wait(20)
                kalman_process.wait(20)
                rosbag_process.wait(20)
                save_process.wait(20)
                finetune_process.wait(20)
                save2_process.wait(20)
                
                time.sleep(5)
                try:
                    all_pids = psutil.pids()
                    for pid in all_pids:
                        if psutil.pid_exists(pid):
                            proc = psutil.Process(pid)
                            proc_name = proc.name()
                            if 'pose_estimator' in proc_name or 'ros2' in proc_name or 'python3' in proc_name:
                                if pid != os.getpid():
                                    print("killed "+str(pid) + proc.name())
                                    proc.kill()    
                except:
                    pass

                train_process.kill()
                kalman_process.kill()
                rosbag_process.kill()
                save_process.kill()
                finetune_process.kill()
                save2_process.kill()
                time.sleep(2)

                train_process.wait(120)
                kalman_process.wait(120)
                rosbag_process.wait(120)
                save_process.wait(120)
                finetune_process.wait(120)
                save2_process.wait(120)
                time.sleep(5)



    if not SKIP_EVAL:

        from anaconda_path import anaconda_path
        sys.path.append(anaconda_path)
        import lpips
        import torch
        from fused_ssim import fused_ssim
        sys.path.append(".")
        from utils import get_image_names, parse_time, psnr

        num = len(models)
        for i in range(num):
            models.append("ft_"+models[i])
            models.append("ft2_"+models[i])
            models.append("ft3_"+models[i])


        lpips = lpips.LPIPS(net="vgg").cuda()

        metrics_list = []
        model_metrics = []

        model_metrics_dict = {}
        for model in models:
            model_metrics_dict["PSNR"] = 0.0
            model_metrics_dict["SSIM"] = 0.0
            model_metrics_dict["LPIPS"] = 0.0
            model_metrics_dict["MSDE"] = 0.0
            dist_cnt=0
            skipped_datasets = 0

            for dataset in datasets:
                name = model +"_" + dataset
                name = name.replace(' ','')
                name = name.replace('--','-')
                name = name.replace('=','_')
                name = name.replace('.','_')
                TUM_FLAG = "rgbd_dataset" in name
                if len(name) >=100:
                    if name[:3] == 'ft_':
                        name = name[:83] + name[-20:]
                    elif name[:4] == 'ft2_' or name[:4] == 'ft3_':
                        name = name[:84] + name[-20:]
                    else:
                        name = name[:80] + name[-20:]
                print("evaluating "+name)
                
                try:
                    with open(f"{saves_folder}{name}/metadata.json", "r") as f:
                        json_dict = json.load(f)
                except:
                    print("could not open metadata.json")
                    print("SKIPPING "+name)
                    skipped_datasets +=1
                    continue


                if not (("PSNR" in json_dict) and ("SSIM" in json_dict) and ("LPIPS" in json_dict)):
                    print("problem with json dict")
                    print("SKIPPING "+name)
                    skipped_datasets +=1
                    continue

                PSNR = json_dict["PSNR"]
                SSIM = json_dict["SSIM"]
                LPIPS = json_dict["LPIPS"]
                
                #print("original PSNR: " + str(PSNR))
                #print("original SSIM: " + str(SSIM))
                #print("original LPIPS: " + str(LPIPS))

                image_dir = os.path.join(f"{saves_folder}{name}", "test_images")
                image_names = get_image_names(image_dir)
                image_names.sort()
                gt_names = [x for x in image_names if x[:2]=='gt']
                render_names = [x for x in image_names if x[:2]!='gt']

                if len(gt_names) != len(render_names):
                    print("WHY ARE THERE NOT THE SAME NUMBER OF GT AND RENDERED IMAGES ?!?")
                    print("SKIPPING "+name)
                    metrics_list.append(f"{0.0:.4f},{0.0:.4f},{0.0:.4f},{0.0:.4f},{name}\n")
                    skipped_datasets +=1
                    continue

                if TUM_FLAG:
                    gt_pose_list = []
                    with open(f"{TUM_folder}/{dataset}/groundtruth.txt", "r", encoding="utf-8") as f:
                        for line in f:
                            splits = line.split()
                            if '#' in splits[0]:
                                continue
                            data = [float(x) for x in splits[:8]]
                            gt_pose_list.append(data)


                PSNR, SSIM, LPIPS, MSDE = 0.0, 0.0, 0.0, 0.0
                positions=[]
                rotations=[]
                gt_positions=[]
                gt_rotations=[]
                poses=[]
                gt_poses=[]

                for render_name, gt_name in zip(render_names,gt_names):
                    image = cv2.cvtColor(cv2.imread(f"{image_dir}/{render_name}"), cv2.COLOR_BGR2RGB)
                    gt_image = cv2.cvtColor(cv2.imread(f"{image_dir}/{gt_name}"), cv2.COLOR_BGR2RGB)

                    if image.shape != gt_image.shape:
                        image = cv2.resize(image, (gt_image.shape[1], gt_image.shape[0]), interpolation=cv2.INTER_AREA)
                    
                    image = (torch.from_numpy(image).permute(2, 0, 1).cuda().float() / 255)
                    gt_image = (torch.from_numpy(gt_image).permute(2, 0, 1).cuda().float() / 255)

                    
                    mask = (gt_image.sum(0) > 0 if TUM_FLAG else torch.ones_like(gt_image[0].bool()))
                    mask = mask.expand_as(image)
                    image *= mask

                    PSNR += psnr(image[mask], gt_image[mask])
                    SSIM += fused_ssim(image[None], gt_image[None], train=False).item()
                    LPIPS += lpips(image, gt_image).item()

                    if TUM_FLAG:
                        keyframe_list = json_dict["keyframes"]
                        for keyframe in keyframe_list:
                            if keyframe["info"]["name"] == render_name:
                                time = keyframe["info"]["time"]
                                pose = np.array(keyframe["Rt"])
                                break
                        
                        gt_pose=np.eye(4)
                        for i in range(1,len(gt_pose_list)):#find closest gt pose
                            last_time = gt_pose_list[i-1][0]
                            current_time = gt_pose_list[i][0]
                            if (last_time <= time) and (current_time >= time):
                                if abs(time-last_time) < abs(time-current_time):
                                    gt_pose[:3,3] = gt_pose_list[i-1][1:4]
                                    gt_pose[:3,:3] = quat_to_rotmat(np.array(gt_pose_list[i-1][4:]))
                                    
                                else:   
                                    gt_pose[:3,3] = gt_pose_list[i][1:4]
                                    gt_pose[:3,:3] = quat_to_rotmat(np.array(gt_pose_list[i][4:]))
                                break
                        if not np.all(gt_pose == np.eye(4)):
                            positions.append(np.linalg.inv(pose)[:3,3])
                            rotations.append(np.linalg.inv(pose)[:3,:3])
                            gt_positions.append(gt_pose[:3,3])
                            gt_rotations.append(gt_pose[:3,:3])
                            poses.append(np.linalg.inv(pose))
                            gt_poses.append(gt_pose)

                PSNR, SSIM, LPIPS =(PSNR / len(render_names),
                                    SSIM / len(render_names),
                                    LPIPS / len(render_names))
                
                MSDE=0.0
                if TUM_FLAG and len(positions):
                    Rs_map = np.stack(rotations, axis=0)   # (N,3,3)
                    ts_map = np.stack(positions, axis=0)   # (N,3)
                    Rs_world = np.stack(gt_rotations, axis=0)
                    ts_world = np.stack(gt_positions, axis=0)

                    #cross covariance for rotations
                    C = np.zeros((3,3))
                    for Rw, Rm in zip(Rs_world, Rs_map):
                        C += Rw @ Rm.T
                    # SVD -> optimal rotation R_X
                    U, _, Vt = np.linalg.svd(C)
                    R_X = U @ np.diag([1,1, np.linalg.det(U @ Vt)]) @ Vt
                    # Translation: t_X = mean( t_w - R_X t_m )
                    t_X = (ts_world - (R_X @ ts_map.transpose()).transpose()).mean(axis=0)

                    map_pose = np.eye(4)
                    map_pose[:3,:3] = R_X
                    map_pose[:3,3] = t_X

                    for pose, gt_pose in zip(poses,gt_poses):
                        pose_corr = map_pose @ pose
                        error = np.linalg.inv(gt_pose) @ pose_corr
                        #print(np.sum(error[:3,3]**2))
                        MSDE += np.sum(error[:3,3]**2)
                    MSDE = MSDE/len(poses)



                metrics_list.append(f"{PSNR:.4f},{SSIM:.4f},{LPIPS:.4f},{MSDE:.4f},{name}\n")

                if PSNR <= 0 and SSIM <= 0 and LPIPS <= 0:
                    print("SKIPPING "+name)
                    skipped_datasets +=1
                    continue

                if MSDE >0:
                    dist_cnt +=1

                model_metrics_dict["PSNR"] += PSNR
                model_metrics_dict["SSIM"] += SSIM
                model_metrics_dict["LPIPS"] += LPIPS
                model_metrics_dict["MSDE"] += MSDE

            if len(datasets)==skipped_datasets:
                print("SKIPPING WHOLE MODEL "+model)
                continue

            model_metrics_dict["PSNR"] = model_metrics_dict["PSNR"]/(len(datasets)-skipped_datasets)
            model_metrics_dict["SSIM"] = model_metrics_dict["SSIM"]/(len(datasets)-skipped_datasets)
            model_metrics_dict["LPIPS"] = model_metrics_dict["LPIPS"]/(len(datasets)-skipped_datasets)
            if dist_cnt !=0:
                model_metrics_dict["MSDE"] = model_metrics_dict["MSDE"]/dist_cnt
            else:
                model_metrics_dict["MSDE"] = 0.0

            model_name = model.replace(' ','')
            model_name = model_name.replace('--','-')
            model_name = model_name.replace('=','_')
            model_name = model_name.replace('.','_')
            model_metrics.append(f"{model_metrics_dict["PSNR"]:.4f},{model_metrics_dict["SSIM"]:.4f},{model_metrics_dict["LPIPS"]:.4f},{model_metrics_dict["MSDE"]:.4f},{model_name}\n")


        print("Displaying PSNR, SSIM, LPIPS, MSDE for each model & scene")
        print("".join(metrics_list))

        print("Displaying PSNR, SSIM, LPIPS, MSDE for each model ")
        print("".join(model_metrics))

        with open(f"{saves_folder}/metrics.csv", "w") as f:
            f.write("".join(metrics_list))

        with open(f"{saves_folder}/model_metrics.csv", "w") as f:
            f.write("".join(model_metrics))

