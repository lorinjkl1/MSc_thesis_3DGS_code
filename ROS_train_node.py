
import cv2
import rclpy
import time
import numpy as np
import sys
from copy import copy, deepcopy
from rclpy.node import Node
from std_msgs.msg import Header, String, Int32
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, Quaternion, Point
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
#from cv_bridge import CvBridge
from gaussian_splatting_interface.msg import SynchedData
from ROS_training import init, train_cycle, finetune
from utils import quat_to_rotmat, rotmat_to_quat
from anaconda_path import anaconda_path
from args import get_args
sys.path.append(anaconda_path)
import torch




class RosTrain(Node):
    def __init__(self,):
        super().__init__('gaussian_splatting_node')

        self.ENABLE_EVAL = True
        self.USE_DATASET = True
        self.ENABLE_DEBUG_VIEW = False


        self.args = get_args()
        if self.args.TUM_Flag >0:
            self.USE_DATASET=True
        else:
            self.USE_DATASET=False

        #internal buffers (to keep memory allocated between callbacks)
        if self.USE_DATASET:
            self.width = 640
            self.height = 480
        else:
            self.width = 1280 
            self.height = 720
        
        
        #ROS subscriber
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.VOLATILE,
                                history=HistoryPolicy.KEEP_LAST,
                                depth=2) 
        
        qos_profile_deep = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.VOLATILE,
                                history=HistoryPolicy.KEEP_LAST,
                                depth=10) 

        cb_group = MutuallyExclusiveCallbackGroup()

        self.data_sub = self.create_subscription(SynchedData, '/synched_data', self._data_callback, qos_profile,callback_group=cb_group)
        self.data_sub = self.create_subscription(String, '/save_model', self._save_model_callback, qos_profile_deep,callback_group=cb_group)
        self.data_sub = self.create_subscription(Int32, '/global_optimisation_epochs', self._finetune_callback, qos_profile_deep,callback_group=cb_group)
        
        #ROS publishers 
        self.pose_pub = self.create_publisher(PoseStamped, '/map_pose', qos_profile_deep,callback_group=cb_group)
        self.pose_msg = PoseStamped()

        #Persistant Allocations
        self.image_raw = np.zeros((self.height,self.width,3),dtype=np.uint8)
        self.depth_raw = np.zeros((self.height,self.width),dtype=np.uint16)
        self.position=np.zeros((3),dtype=np.float64)
        self.orientation=np.zeros((4),dtype=np.float64)
        self.cam_matrix = np.eye(3,dtype=np.float64)
        self.dist_coeffs = np.zeros((5),dtype=np.float64)
        self.time_stamp = 0.0
        self.secs = 0
        self.nanosecs = 0 
        self.pub_header = Header()

        #debug variables
        self.debug_value = 0.0
        self.debug_count = 0
        self.perf_cnt_tot = 0
        self.max_time = 0


        #initialise model
        self.init_gaussian_splatting()
        #this print is important for eval
        print("__finished_init__",flush=True)



    def _save_model_callback(self,msg:String):
        name = msg.data
        folder = 'ros_saves_final/'

        print("saving model to: "+folder+name,flush=True)

        state = self.scene_model.inference_mode
        self.scene_model.inference_mode = True

        self.scene_model.save(folder+name)
        self.scene_model.inference_mode = state
        #this print is important for eval
        print("__model_saved__",flush=True)


    def _finetune_callback(self,msg:Int32):
        print("finetuning for " + str(msg.data)+" epochs",flush=True)
        finetune(self_ref=self,epochs=msg.data)
        #this print is important for eval
        print("__finetune_finished__",flush=True)
        



    def _data_callback(self,msg:SynchedData):
        print(f"got data "+str(self.index),flush=True)
        self.perf_cnt_tot = time.perf_counter_ns()

        self._unpack_msg(msg)
        self.do_training_cycle()# does async training


    def _unpack_msg(self,msg:SynchedData):
        self.time_stamp = np.float64(msg.header.stamp.sec) + np.float64(msg.header.stamp.nanosec)/1000000000.0
        self.secs = msg.header.stamp.sec
        self.nanosecs = msg.header.stamp.nanosec
        self.cam_matrix = np.reshape(np.array(msg.cam_matrix,dtype=np.float64),(3,3))
        self.dist_coeffs = np.array(msg.dist_coeffs,dtype=np.float64)
        self.height = msg.height
        self.width = msg.width
        self.position[0] = copy(msg.pose.position.x)
        self.position[1] = copy(msg.pose.position.y)
        self.position[2] = copy(msg.pose.position.z)
        self.orientation[0] = copy(msg.pose.orientation.w)
        self.orientation[1] = copy(msg.pose.orientation.x)
        self.orientation[2] = copy(msg.pose.orientation.y)
        self.orientation[3] = copy(msg.pose.orientation.z)
        self.pub_header = deepcopy(msg.header)

        self.depth_raw = np.reshape(np.array(msg.depth,dtype=np.uint16),(self.height,self.width))#range 0 - 65535 in mm
        #self.depth_raw = cv2.undistort(src=self.depth_raw,cameraMatrix=self.cam_matrix, distCoeffs= self.dist_coeffs)
        self.image_raw = np.reshape(np.array(msg.image,dtype=np.uint8),(self.height,self.width,3))#range 0 - 255
        #self.image_raw = cv2.undistort(src=self.image_raw,cameraMatrix=self.cam_matrix , distCoeffs= self.dist_coeffs)
        #undistortion produces issues in depth image. because the images need to be aligned, both are not undistorted

        


    def init_gaussian_splatting(self,):
        self.viewer, self.detector, self.matcher, self.pose_initializer, self.dense_extractor, self.triangulator, self.scene_model, self.runtimes, self.focal  = init(width=self.width,height=self.height,args=self.args)
        self.index = 0

        self.downsampling = self.args.downsampling
        self.prev_desc_kpts = None
        self.n_active_keyframes = 0
        self.n_keyframes = 0
        self.needs_reboot = False
        self.bootstrap_keyframe_dicts = []
        self.bootstrap_desc_kpts = []
        self.metrics = {}
        self.Rts = torch.eye(4, device="cuda")[None].repeat(16, 1, 1)  #.repeat(n_cams, 1, 1)
        self.f = None


    def do_training_cycle(self,):
        self._prepare_data()
        result = train_cycle(self_ref=self)
        self.index +=1
        


    def _prepare_data(self,):
        if self.downsampling > 0.0 and self.downsampling != 1.0: 
            frame = cv2.resize(
                self.image_raw,
                (0, 0),
                fx=1 / self.downsampling,
                fy=1 / self.downsampling,
                interpolation=cv2.INTER_AREA)

            depth_frame = cv2.resize(
                self.depth_raw,
                (0, 0),
                fx=1 / self.downsampling,
                fy=1 / self.downsampling,
                interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            frame = self.image_raw
            depth_frame = self.depth_raw.astype(np.float32)

        
        depth_frame[depth_frame >= 10000] = 0.0 #over 10m = no depth info
        depth_frame[depth_frame <= 300] = 0.0 #under 20cm = noise
        depth_frame = depth_frame / 1000.0 #convert to meters

        depth_frame[depth_frame != 0.0] = 1.0 / depth_frame[depth_frame != 0.0] #invert depth
        self.idepth = torch.from_numpy(depth_frame).cuda().float() 

        depth_conv_np = np.ones_like(depth_frame,dtype=np.float32) * 0.96 # for now make all confidences same 
        depth_conv_np[depth_frame<=0.0] = 0.0 # 0 where there is no depth data,
        self.depth_conv = torch.from_numpy(depth_conv_np).cuda().float()


        if self.USE_DATASET:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self.image = torch.from_numpy(frame).permute(2, 0, 1).cuda().float() / 255.0

        fx = self.cam_matrix[0,0]# *self.width
        fy = self.cam_matrix[1,1]# *self.height

        if self.ENABLE_DEBUG_VIEW:
            #from matplotlib import pyplot as plt
            #plt.hist(depth_frame.ravel(),350,[0,3.5])
            #plt.imshow(depth_frame, 'gray')
            cv2.imshow('debug_image',frame)
            cv2.imshow('debug_depth',depth_frame/np.max(depth_frame))
            cv2.waitKey(10)
            #plt.show()

        self.info = {"is_test": False}
        if self.ENABLE_EVAL:
            if (self.index % 20) ==0:
                self.info = {"is_test": True}
        
        self.info["name"] = "frame_"+str(self.index) +".png"

        Rt= np.eye(4)
        Rt[0:3,0:3] = quat_to_rotmat(self.orientation.copy())
        Rt[0:3,3] = self.position.copy()

        self.Rt = torch.from_numpy(Rt).cuda().float()
        self.info["Rt"] = torch.from_numpy(np.eye(4)).cuda().float()
        self.info["focal"] = torch.tensor([(fx+fy)/2.0], device="cuda")
        self.info["time"] = self.time_stamp


    def publish_pose(self,keyframe):
        if not keyframe is None:

            pose_mat = keyframe.get_Rt().clone().detach().cpu().numpy()
            quat = rotmat_to_quat(pose_mat[:3, :3])

            self.pose_msg.header = self.pub_header
            self.pose_msg.header.stamp.sec = self.secs
            self.pose_msg.header.stamp.nanosec = self.nanosecs
            self.pose_msg.header.frame_id = 'map' 
            self.pose_msg.pose.orientation.w = float(quat[0])
            self.pose_msg.pose.orientation.x = float(-quat[1]) 
            self.pose_msg.pose.orientation.y = float(-quat[2])
            self.pose_msg.pose.orientation.z = float(-quat[3])
            self.pose_msg.pose.position.x = float(pose_mat[0,3])
            self.pose_msg.pose.position.y = float(pose_mat[1,3])
            self.pose_msg.pose.position.z = float(pose_mat[2,3])
            self.pose_pub.publish(self.pose_msg)


def main(args=None):
    try:
        rclpy.init(args=args)

        ros_loader = RosTrain()
        rclpy.spin(ros_loader)
    except:
        try:
            ros_loader.scene_model.join_optimization_thread()
        except:
            pass
        cv2.waitKey(1)
        ros_loader.destroy_node()
        rclpy.shutdown()




if __name__ == '__main__':
    main()
