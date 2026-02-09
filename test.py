                



import psutil
import os
import signal
import subprocess


if __name__ == "__main__":
#    all_pids = psutil.pids()
#    print(all_pids)
#    for pid in all_pids:
#        proc = psutil.Process(pid)
#        #print(proc.name())
#        if proc.name() == 'pose_estimator_TUM':
#            os.kill(pid, signal.SIGTERM)
#            proc.kill()
#            print("KILLED "+str(pid))
#
#        if proc.name() == 'pose_estimator':
#            os.kill(pid, signal.SIGTERM)
#            proc.kill()
#            print("KILLED "+str(pid))



    saves_folder = "ros_saves/"
    TUM_folder = "rosbags/TUM_ros2_bags/"
    Our_folder = "rosbags/Our_ros2_bags/"

    dataset="rosbag2_bfh_5"


    cmd = ["ros2", "bag", "play", "-i", f"{Our_folder}{dataset}/{dataset}_0.mcap"]
                    
    print("starting training")
    rosbag_process = subprocess.Popen(cmd, shell=False, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

    while True:

        if not rosbag_process.poll() is None:
            print("rosbag finished")
            break
                