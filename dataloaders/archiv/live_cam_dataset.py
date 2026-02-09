
import sys
sys.path.append('/home/lorin/anaconda3/envs/onthefly_nvs/lib/python3.12/site-packages')

import numpy as np
import time
import queue
from threading import Thread
import torch
from torch import Tensor
import cv2

#from .realsense_depth_camera_class import RealsenseCam



class LiveCam:
    def __init__(self, downsampling:float = None,debug_view = False):

        self.enable_depth = True
        if downsampling != None:
            self.downsampling = downsampling
        else:
            self.downsampling = 1.0

        self.frame_queue = queue.Queue(maxsize=1)
        self.running = True
        self.cam = None
        self.debug_view = debug_view

        # Thread to get frames from the video stream
        #self.capture_thread = Thread(target=self._capture_frames, daemon=True)
        self.capture_thread = Thread(target=self._capture_frames_ROS, daemon=True)
        
        self.capture_thread.start()
        #self.num_frames = 0
    

    def _connect(self):
        pass
#        if self.cam is not None:
#            return
#
#        if self.enable_depth:
#            #from .realsense_depth_camera_class import RealsenseCam
#            #cam = RealsenseCam()
#            pass
#        else:
#            #cam = MY_CAMERA() ##########################################
#            print("NON DEPTH CAMERA IS NOT IMPLEMENTED YET !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
#            pass
#
#
#        print("Connected to camera")
#        self.cam = cam
        

    def _capture_frames(self) -> None:# OLDOLD
        while self.running:
            if self.cam is None:
                self._connect() 
                #time.sleep(1.0) #maybe wait for retrying connection 
                continue
            if self.enable_depth:
                no_error, frame = self.cam.get_frame() #################
                #frame = (img, depth) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            else:
                no_error, frame = self.cam.get_frame()

            if not no_error:
                print("Failed to read next frame from camera")
                # should I disconnect and reconnect the cam?!????
                # self.cam = None
                time.sleep(0.01) # how long should I wait for trying next frame?
                continue

            if not self.frame_queue.empty():
                self.frame_queue.get()  # Discard the older frame to put newest frame
            self.frame_queue.put(frame)


    def _capture_frames_ROS(self) -> None:

        import rclpy
        from gaussian_splatting_SLAM.ros_loader import RosLoader

        rclpy.init()
        ros_loader = RosLoader(queue_ptr=self.frame_queue)
        rclpy.spin(ros_loader)

        ros_loader.destroy_node()
        rclpy.shutdown()

        

        



    def getnext(self) -> tuple[Tensor, dict]:
        frame = self.frame_queue.get(block=True) # wait for next frame 

        if self.enable_depth:
            depth_frame = frame[1]
            frame = frame[0]

        #self.num_frames += 1
        #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.downsampling > 0.0 and self.downsampling != 1.0: 
            frame = cv2.resize(
                frame,
                (0, 0),
                fx=1 / self.downsampling,
                fy=1 / self.downsampling,
                interpolation=cv2.INTER_AREA,
            )
            if self.enable_depth:
                depth_frame = cv2.resize(
                    depth_frame,
                    (0, 0),
                    fx=1 / self.downsampling,
                    fy=1 / self.downsampling,
                    interpolation=cv2.INTER_AREA,
                )

            
        image = torch.from_numpy(frame).permute(2, 0, 1).cuda().float() / 255.0
        if self.enable_depth:
            depth = torch.from_numpy(depth_frame).cuda().float() / 1000.0 # depth in meters ... is this okay? do we need in range 0...1 ?????
            depth_conv_np = np.ones_like(depth_frame,dtype=np.float32) / 10.0 # for now make all confidences 0.1 ... I dont know what would be best......
            depth_conv_np[depth_frame==0.0] = 0.00000000000000001 # where there is no depth data, put small number - (or big???) ################################# could/should be 0???????
            depth_conv = torch.from_numpy(depth_conv_np).cuda().float()


        if self.debug_view:
            cv2.imshow('debug_image',frame)
            if self.enable_depth:
                cv2.imshow('debug_depth',depth_frame)
            cv2.waitKey(1)

        info = {"is_test": False}
        if self.enable_depth:
            return image, depth, depth_conv, info # Should I put image, depth, depth_conv into single tensor to make typehint of function correct?!?!?!?!??????
        else:
            return image, info

    def get_image_size(self):
        if self.enable_depth:
            frame ,_,_,_= self.getnext()
        else:
            frame ,_ = self.getnext()
        #self.num_frames -= 1
        return frame.shape[-2], frame.shape[-1]

    def stop(self) -> None:
        self.running = False
        #self.cam.close_cam() #################################
        self.capture_thread.join()
    
    def __len__(self):
        # Arbitrary large number as we don't know the length of a stream
        return 100_000_000  







if __name__ == "__main__":
    enable_depth=True
    cam = LiveCam(enable_depth=enable_depth)

    while True:
        if enable_depth:
            img, depth, depth_conv, info = cam.getnext()
            img = img.permute(1, 2, 0).cpu() * 255.0
            img = img.numpy()
            depth = depth.cpu()
            depth = depth.numpy()
        else:
            img, info = cam.getnext()
            img = img.cpu()
            img = img.numpy()
        

        if enable_depth:
            depth_color = cv2.applyColorMap(np.clip((depth*255.0)/5,0,255).astype(np.uint8), cv2.COLORMAP_JET) # normalise to 5 meters 
            depth_color[depth==0.0,:]=np.array([255,255,255])
            cv2.imshow("Depth",cv2.resize(depth_color,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))

        print(img.shape)
        img = np.clip(img,0,255).astype(np.uint8)
        cv2.imshow("Hello",cv2.resize(img,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))
        if cv2.waitKey(100)== ord('q'):
            break


    cam.stop()