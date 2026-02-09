import os
import time
import sys
import numpy as np
from threading import Thread

from anaconda_path import anaconda_path
sys.path.append(anaconda_path)
import torch
from tqdm import tqdm
from socketserver import TCPServer
from http.server import SimpleHTTPRequestHandler
#from args import get_args

from poses.feature_detector import Detector
from poses.matcher import Matcher
from poses.pose_initializer import PoseInitializer
from poses.triangulator import Triangulator
from scene.dense_extractor import DenseExtractor
from scene.keyframe import Keyframe
from scene.scene_model import SceneModel
from gaussianviewer import GaussianViewer
from webviewer.webviewer import WebViewer
from graphdecoviewer.types import ViewerMode
from utils import align_mean_up_fwd, increment_runtime




def init(width,height,args):

    torch.random.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)

    # Initialize modules
    print("Initializing modules and running just in time compilation, may take a while...",flush=True)
    max_error = max(args.match_max_error * width, 1.5)
    print("matcher...",flush=True)
    matcher = Matcher(args.fundmat_samples, max_error)
    print("triangulator...",flush=True)
    triangulator = Triangulator(args.num_kpts, args.num_prev_keyframes_miniba_incr, max_error)
    print("pose initialiser...",flush=True) #takes long time...
    f_init = 638.0
    pose_initializer = PoseInitializer(width, height, triangulator, matcher, 2 * max_error, f_init, args)
    focal = pose_initializer.f_init 
    print("dense extractor...",flush=True)
    dense_extractor = DenseExtractor(width, height)
    print("scene model...",flush=True)
    scene_model = SceneModel(width, height, args, matcher)
    print("detector...",flush=True)
    detector = Detector(args.num_kpts, width, height)

    print("viewer...",flush=True)
    # Initialize the viewer
    if args.viewer_mode in ["server", "local"]:
        viewer_mode = ViewerMode.SERVER if args.viewer_mode == "server" else ViewerMode.LOCAL
        viewer = GaussianViewer.from_scene_model(scene_model, viewer_mode)
        viewer_thd = Thread(target=viewer.run, args=(args.ip, args.port), daemon=True)
        viewer_thd.start()
        viewer.throttling = True # Enable throttling when training
    elif args.viewer_mode == "web":
        ip = "0.0.0.0"
        server = TCPServer((ip, 8000), SimpleHTTPRequestHandler)
        server_thd = Thread(target=server.serve_forever, daemon=True)
        server_thd.start()
        print(f"Visit http://{ip}:8000/webviewer to for the viewer",flush=True)

        viewer = WebViewer(scene_model, args.ip, args.port)
        viewer_thd = Thread(target=viewer.run, daemon=True)
        viewer_thd.start()
    elif args.viewer_mode == "none":
        viewer=None
    

    # Dict of runtimes for each step
    runtimes = ["Load", "BAB", "tri", "BAI", "Add", "Init", "Opt", "anc"]
    runtimes = {key: [0, 0] for key in runtimes}
    

    return viewer, detector, matcher, pose_initializer,dense_extractor, triangulator, scene_model, runtimes, focal



def train_cycle(self_ref,):


    ## Scene reconstruction
    print(f"Starting reconstruction cycle "+str(self_ref.index),flush=True)
    
    start_time = time.time()

    if self_ref.args.viewer_mode == "web":
        self_ref.viewer.trainer_state = "running"
        # Paused
        while self_ref.viewer.state == "stop":
            time.sleep(0.1)
        # Finish reconstruction
        if self_ref.viewer.state == "finish":
            self_ref.viewer.trainer_state = "finish"
            return -1
    
    if self_ref.n_keyframes == 0: # first frame
        self_ref.prev_desc_kpts = self_ref.detector(self_ref.image)
        self_ref.bootstrap_keyframe_dicts = [{"image": self_ref.image,"idepth":self_ref.idepth,"depth_conv":self_ref.depth_conv ,"info": self_ref.info}]
        self_ref.bootstrap_desc_kpts = [self_ref.prev_desc_kpts]
        self_ref.n_keyframes += 1
        return 0 
    

    desc_kpts = self_ref.detector(self_ref.image)
    # Match features between the previous and current frame
    curr_prev_matches = self_ref.matcher(desc_kpts, self_ref.prev_desc_kpts)
    # Determine if we should add a keyframe based on the matches
    dist = torch.norm(curr_prev_matches.kpts - curr_prev_matches.kpts_other, dim=-1)
    should_add_keyframe = (dist.median() > max(self_ref.args.min_displacement * self_ref.width, 30) and len(curr_prev_matches.kpts) > self_ref.args.min_num_inliers)
    # Always add test frames so we estimate their poses
    should_add_keyframe |= self_ref.info["is_test"]
    increment_runtime(self_ref.runtimes["Load"], start_time)

    if should_add_keyframe:
        print("adding keyframe... ",flush=True)
        ## Bootstrap
        # Accumulate keyframes for pose initialization
        if self_ref.n_keyframes < self_ref.args.num_keyframes_miniba_bootstrap:
            self_ref.bootstrap_keyframe_dicts.append({"image": self_ref.image,"idepth":self_ref.idepth,"depth_conv":self_ref.depth_conv ,"info": self_ref.info})
            self_ref.bootstrap_desc_kpts.append(desc_kpts)

        if self_ref.n_keyframes == self_ref.args.num_keyframes_miniba_bootstrap - 1:
            print("bootstrapping... ",flush=True)
            start_time = time.time()
            self_ref.Rts, self_ref.f, _ = self_ref.pose_initializer.initialize_bootstrap(self_ref.bootstrap_desc_kpts)
            self_ref.focal = self_ref.f.cpu().item() 
            increment_runtime(self_ref.runtimes["BAB"], start_time)
            for index, (keyframe_dict, desc_kpts, Rt) in enumerate(zip(self_ref.bootstrap_keyframe_dicts, self_ref.bootstrap_desc_kpts, self_ref.Rts)):
                start_time = time.time()
                if self_ref.args.use_colmap_poses:
                    Rt = keyframe_dict["info"]["Rt"]
                    self_ref.f = keyframe_dict["info"]["focal"]
                keyframe = Keyframe(
                    keyframe_dict["image"],
                    keyframe_dict["idepth"],
                    keyframe_dict["depth_conv"],
                    keyframe_dict["info"],
                    desc_kpts,
                    Rt,
                    index,
                    self_ref.f,
                    self_ref.dense_extractor,
                    self_ref.triangulator,
                    keyframe_dict["info"]["is_test"],
                    self_ref.args,
                )
                self_ref.scene_model.add_keyframe(keyframe, self_ref.f)
                increment_runtime(self_ref.runtimes["Add"], start_time)
            if self_ref.args.viewer_mode not in ["none", "web"]:
                self_ref.viewer.reset_intrinsics("point_view")

            for index in range(self_ref.args.num_keyframes_miniba_bootstrap):
                start_time = time.time()
                self_ref.scene_model.add_new_gaussians(index)
                increment_runtime(self_ref.runtimes["Init"], start_time)
            start_time = time.time()
            # Run initial optimization on the bootstrap keyframes
            self_ref.scene_model.optimize_async(self_ref.args.num_iterations)
#            self_ref.scene_model.optimization_loop(self_ref.args.num_iterations)
            increment_runtime(self_ref.runtimes["Opt"], start_time)
            last_reboot = self_ref.n_keyframes


        ## Reboot
        if (self_ref.args.enable_reboot and self_ref.scene_model.approx_cam_centres is not None and len(self_ref.scene_model.anchors)):
            # Check if the camera baseline is a lot smaller or larger than expected
            last_centers = self_ref.scene_model.approx_cam_centres[-20:]
            rel_dist = torch.norm(last_centers[1:] - last_centers[:-1], dim=-1).mean()
            self_ref.needs_reboot = (rel_dist > 0.1 * 5 or rel_dist < 0.1 / 3) and self_ref.n_keyframes - last_reboot > 50
        if self_ref.needs_reboot:
            print("rebooting... ",flush=True)
            # Reboot: run mini BA on the last 8 keyframes
            bs_kfs = self_ref.scene_model.keyframes[-8:]
            self_ref.bootstrap_desc_kpts = [bs_kf.desc_kpts for bs_kf in bs_kfs]
            in_Rts = torch.stack([kf.get_Rt() for kf in bs_kfs])
            self_ref.Rts, _, final_residual = self_ref.pose_initializer.initialize_bootstrap(self_ref.bootstrap_desc_kpts, rebooting=True)
            # Check if the reboot succeeded
            if final_residual < max(self_ref.args.match_max_error * self_ref.width, 1.5) * 0.5:
                self_ref.Rts = align_mean_up_fwd(self_ref.Rts, in_Rts)
                for Rt, keyframe in zip(self_ref.Rts, bs_kfs):
                    keyframe.set_Rt(Rt)
                # Reset the scene model and reinitialize the gaussians
                self_ref.scene_model.reset()
                for i in range(3, 0, -1):
                    self_ref.scene_model.add_new_gaussians(-i)
                for _ in range(3 * self_ref.args.num_iterations):
                    self_ref.scene_model.optimization_step()
                self_ref.needs_reboot = False
                last_reboot = self_ref.n_keyframes

        ## Incremental reconstruction
        # Incremental pose initialization
        if self_ref.n_keyframes >= self_ref.args.num_keyframes_miniba_bootstrap:
            print("optimising... ",flush=True)
            start_time = time.time()
            prev_keyframes = self_ref.scene_model.get_prev_keyframes(self_ref.args.num_prev_keyframes_miniba_incr, True, desc_kpts)
            increment_runtime(self_ref.runtimes["tri"], start_time)
            start_time = time.time()
            Rt = self_ref.pose_initializer.initialize_incremental(prev_keyframes, desc_kpts, self_ref.n_keyframes, self_ref.info["is_test"], self_ref.image, self_ref.Rt)
            increment_runtime(self_ref.runtimes["BAI"], start_time)
            start_time = time.time()
            if Rt is not None:
                if self_ref.args.use_colmap_poses: #maybe for datasets without IMU
                    Rt = self_ref.info["Rt"]
                keyframe = Keyframe(
                    self_ref.image,
                    self_ref.idepth,
                    self_ref.depth_conv,
                    self_ref.info,
                    desc_kpts,
                    Rt,
                    self_ref.n_keyframes,
                    self_ref.f,
                    self_ref.dense_extractor,
                    self_ref.triangulator,
                    self_ref.info["is_test"],
                    self_ref.args,
                )
                self_ref.scene_model.add_keyframe(keyframe)
                increment_runtime(self_ref.runtimes["Add"], start_time)
                # Gaussian initialization
                start_time = time.time()
                self_ref.scene_model.add_new_gaussians()
                increment_runtime(self_ref.runtimes["Init"], start_time)
                start_time = time.time()

                self_ref.scene_model.optimize_async(self_ref.args.num_iterations)
                #self_ref.scene_model.optimization_loop(self_ref.args.num_iterations)
                print("sleep for optimisation....",flush=True)
                time.sleep(0.05)
                self_ref.publish_pose(keyframe) 

            else:
                should_add_keyframe = False
                print("!! did not get valid pose from pose initializer ",flush=True)
                return 0


        ## Check if anchor creation is needed based on the primitives' size 
        start_time = time.time()
        self_ref.scene_model.place_anchor_if_needed()
        increment_runtime(self_ref.runtimes["anc"], start_time)

        self_ref.n_keyframes += 1
        if not self_ref.info["is_test"]:
            self_ref.prev_desc_kpts = desc_kpts

        ## Intermediate evaluation
        if (self_ref.n_keyframes % self_ref.args.test_frequency == 0 and self_ref.args.test_frequency > 0 and (self_ref.args.test_hold > 0 or self_ref.args.eval_poses)):
            self_ref.metrics = self_ref.scene_model.evaluate(self_ref.args.eval_poses)

        ## Save intermediate model
        if (self_ref.index % self_ref.args.save_every == 0 and self_ref.args.save_every > 0):
            self_ref.scene_model.save(os.path.join(self_ref.args.model_path, "progress", f"{self_ref.index:05d}"))
    return 0 



def finetune(self_ref,epochs):
    # Fine tuning after initial reconstruction
    self_ref.scene_model.join_optimization_thread()
    torch.cuda.empty_cache()
    self_ref.scene_model.inference_mode = False

    for epoch in range(epochs):
        # Run fine-tuning
        print("finetune epoch " + str(epoch+1),flush=True)
        self_ref.scene_model.finetune_epoch()




if __name__ == "__main__":
    pass