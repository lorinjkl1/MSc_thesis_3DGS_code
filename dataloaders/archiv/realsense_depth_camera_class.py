import pyrealsense2 as rs
import cv2
import numpy as np
import string
import torch
from torch import Tensor
from matplotlib import pyplot as plt


class RealsenseCam:
    def __init__(self):
        self._init_cam()



    def _init_cam(self):

        self.pipeline = rs.pipeline()
        ctx = rs.context()

        device = ctx.query_devices()[0]  # Assumes only one device is connected !!!!!!!!!!!!!!!!!!

        json_file_path = "/home/lorin/ws_realsense/mysettingsNEW455_10.json"
        with open(json_file_path, 'r') as f:
            json_text = f.read()

        advanced_mode = rs.rs400_advanced_mode(device)
        if not advanced_mode.is_enabled():
            print("Enabling advanced mode...")
            advanced_mode.toggle_advanced_mode(True)
            cv2.waitKey(5000) # wait to restart the device in advanced mode...
            # Re-acquire device handle in advanced mode
            device = ctx.query_devices()[0]
            advanced_mode = rs.rs400_advanced_mode(device)

        advanced_mode.load_json(json_text)


        # Start the pipeline
        config = rs.config()

        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 5)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 5)
        #enable pose stream !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


        profile = self.pipeline.start(config)

        #stream_color = profile.get_stream(rs.stream.color)
        #intrinsics_color = stream_color.as_video_stream_profile().get_intrinsics()
        

        #stream_depth = profile.get_stream(rs.stream.depth) # Fetch stream profile for depth stream
        #intrinsics_depth = stream_depth.as_video_stream_profile().get_intrinsics()

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        self.align = rs.align(rs.stream.color) # align depth to color -> color image is 'complete' but overall fov is a bit smaller than if aligning color to depth




    
    def get_frame(self):
        no_error = True
 
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)

        self.depth = aligned_frames.get_depth_frame()
        self.color = aligned_frames.get_color_frame()
        self.pose = aligned_frames.get_pose_frame() # POSE FRAME Framerete ???!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        
        #depth_intrinsics = rs.video_stream_profile(self.depth.profile).get_intrinsics() # the intrinsics are the same after aligning :)
        color_intrinsics = rs.video_stream_profile(self.color.profile).get_intrinsics()
            
        self.img_np = np.asarray(self.color.get_data(),dtype=np.float32)#range 0 - 255
        self.depth_np = np.asarray(self.depth.get_data(),dtype=np.float32)#range 0 - 65535 in mm


        self.ret_img = np.clip(self.img_np,0,255).astype(np.uint8)#this clip is not strictly needed.. i think
        return no_error, (self.ret_img, self.depth_np) #for now we keep depth as 32bit float... MAYBE CHANGE IN FUTURE !!!!!!!!!!!!!!!!



    def close_cam(self):
        print("Stopping acquisition...")
        self.pipeline.stop()




if __name__ == "__main__":
    cam = RealsenseCam()

    while True:
        _,frame = cam.get_frame()
        img, depth = frame
        print("depth range : "+ str(np.min(depth)) + " - " + str(np.max(depth)))
        
        #hist = cv2.calcHist([depth], [0], None, [65535], [0, 65535])
        #plt.plot(hist)
        #plt.show()

        depth_color = cv2.applyColorMap(np.clip((depth*255.0)/5000,0,255).astype(np.uint8), cv2.COLORMAP_JET) # normalise to 5 meters 
        #print("new depth range : "+ str(np.min(depth_color[:,:,2])) + " - " + str(np.max(depth_color[:,:,2])))
        depth_color[depth==0.0,:]=np.array([255,255,255])
        cv2.imshow("Image",cv2.resize(img,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))
        cv2.imshow("Depth",cv2.resize(depth_color,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))
        if cv2.waitKey(50)== ord('q'):
            break


    cam.close_cam()