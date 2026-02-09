from ids_peak import ids_peak
from ids_peak_ipl import ids_peak_ipl
from ids_peak import ids_peak_ipl_extension
import cv2
import numpy as np
import string
import torch
from torch import Tensor





class IdsCam:
    def __init__(self, downsampling:float = None):
        self.init_cam()
        self.running = True
        self.downsampling = downsampling

    def init_cam(self,):
        # Initialize library
        ids_peak.Library.Initialize()

        # Create a DeviceManager object
        self.device_manager = ids_peak.DeviceManager.Instance()
        self.device_manager.Update()

        # Exit program if no device was found
        if self.device_manager.Devices().empty():
            print("No device found. Exiting Program.")
            return -1

        # Open the first device
        self.device = self.device_manager.Devices()[0].OpenDevice(
            ids_peak.DeviceAccessType_Control)
        
        # Nodemap for accessing GenICam nodes
        self.remote_nodemap = self.device.RemoteDevice().NodeMaps()[0]


        # Load default camera settings
        self.remote_nodemap.FindNode("UserSetSelector").SetCurrentEntry("Default")
        self.remote_nodemap.FindNode("UserSetLoad").Execute()
        self.remote_nodemap.FindNode("UserSetLoad").WaitUntilDone()

        # stop aquisition for setting the settings
        self.remote_nodemap.FindNode("AcquisitionStop").Execute()
        self.remote_nodemap.FindNode("AcquisitionStop").WaitUntilDone()


        #get boot status
        value = self.remote_nodemap.FindNode("DeviceBootStatus").CurrentEntry().SymbolicValue()
        print(str(value))
        value = self.remote_nodemap.FindNode("DeviceBootStatusAdditionalInfo1").Value()
        print(str(value))
        value = self.remote_nodemap.FindNode("DeviceBootStatusAdditionalInfo2").Value()
        print(str(value))

        #aquisition mode
        self._set_symbolic_value("AcquisitionMode","Continuous")

        #trigger selector
        self._set_symbolic_value("TriggerSelector","ExposureStart")

        #trigger mode
        #self._set_symbolic_value("TriggerMode","On")

        #trigger source
        #self._set_symbolic_value("TriggerSource","Software")

        #trigger mode
        self._set_symbolic_value("TriggerMode","Off")

        #aquisition framerate -> is not needed with software trigger
        self._set_float_value("AcquisitionFrameRate",2.0)

        #exposure time
        #self._set_float_value(remote_nodemap,"ExposureTime",40000)
        self._set_float_value("ExposureTime",20000)

        #gain selector = AnalogAll
        self.remote_nodemap.FindNode("GainSelector").SetCurrentEntry("AnalogAll")
        #gain 
        self._set_float_value("Gain",3)

        #black level 
        self._set_float_value("BlackLevel",5)

        # WHITEBALANCE:
        #GainSelector = DigitalRed;
        self.remote_nodemap.FindNode("GainSelector").SetCurrentEntry("DigitalRed")
        self._set_float_value("Gain",1.3)

        #GainSelector = DigitalGreen;
        self.remote_nodemap.FindNode("GainSelector").SetCurrentEntry("DigitalGreen")
        self._set_float_value("Gain",1.0)

        #GainSelector = DigitalBlue;
        self.remote_nodemap.FindNode("GainSelector").SetCurrentEntry("DigitalBlue")
        self._set_float_value("Gain",2.4)

        #BinningSelector = Sensor;
        self._set_symbolic_value("BinningSelector","Sensor")
        #BinningHorizontal = 2;
        self._set_float_value("BinningHorizontal",2)
        #BinningVertical = 2;
        self._set_float_value("BinningVertical",2)
        
        #PixelFormat = BayerRG8;
        self._set_symbolic_value("PixelFormat","BayerGR8")

        #set roi to full sensor
        self._set_float_value("OffsetX",0)
        self._set_float_value("OffsetY",0)
        self._set_float_value("Width",self.remote_nodemap.FindNode("Width").Maximum())
        self._set_float_value("Height",self.remote_nodemap.FindNode("Height").Maximum())

        # Open first data stream
        self.data_streams = self.device.DataStreams()
        if self.data_streams.empty():
            print("ERRORRRR")

        self.data_stream = self.device.DataStreams()[0].OpenDataStream()
        # Buffer size
        payload_size = self.remote_nodemap.FindNode("PayloadSize").Value()

        # Minimum number of required buffers
        buffer_count_max = self.data_stream.NumBuffersAnnouncedMinRequired()

        self.data_stream.Flush(ids_peak.DataStreamFlushMode_DiscardAll)
        # Allocate buffers and add them to the pool
        for buffer_count in range(buffer_count_max+3):
            # Let the TL allocate the buffers
            buffer = self.data_stream.AllocAndAnnounceBuffer(payload_size)
            # Put the buffer in the pool
            self.data_stream.QueueBuffer(buffer)

        self.img_np = np.zeros((self.remote_nodemap.FindNode("Width").Maximum(),self.remote_nodemap.FindNode("Height").Maximum(),3),dtype=np.float32)
        self.ret_img = np.zeros((self.remote_nodemap.FindNode("Width").Maximum(),self.remote_nodemap.FindNode("Height").Maximum(),3),dtype=np.uint8)


        #self._set_float_value("DeviceLinkThroughputLimit",256000000)
        self._set_float_value("DeviceLinkThroughputLimit",108000000)
        

        # Lock writeable nodes during acquisition
        self.remote_nodemap.FindNode("TLParamsLocked").SetValue(1)

        print("Starting acquisition...")
        print(str(self.data_stream.IsGrabbing()))
        
        self.data_stream.StartAcquisition()
        self.remote_nodemap.FindNode("AcquisitionStart").Execute()
        self.remote_nodemap.FindNode("AcquisitionStart").WaitUntilDone()
        cv2.waitKey(100)




    def _set_symbolic_value(self,node_name:string,new_value:string):
        value = self.remote_nodemap.FindNode(node_name).CurrentEntry().SymbolicValue()
        print(str(value))
        self.remote_nodemap.FindNode(node_name).SetCurrentEntry(new_value)
        value = self.remote_nodemap.FindNode(node_name).CurrentEntry().SymbolicValue()
        print(str(value))


    def _set_float_value(self,node_name:string,new_value:float | int):
        value = self.remote_nodemap.FindNode(node_name).Value()
        print(str(value))
        self.remote_nodemap.FindNode(node_name).SetValue(new_value)
        value = self.remote_nodemap.FindNode(node_name).Value()
        print(str(value))



    def take_pic(self):
        print(str(self.data_stream.NumBuffersQueued()))
        print(str(self.data_stream.NumBuffersAwaitDelivery()))
        print(str(self.data_stream.NumBuffersDelivered()))
        
        buffer = self.data_stream.WaitForFinishedBuffer(2000)
        #convert bayer img to rgb
        img=ids_peak_ipl_extension.BufferToImage(buffer).ConvertTo(ids_peak_ipl.PixelFormatName_BGR8 ,ids_peak_ipl.ConversionMode_Fast)

        self.img_np = img.get_numpy().astype(np.float32)
        #self.img_np = self.img_np / 255.0

        #self.img_np=cv2.GaussianBlur(src=self.img_np,dst=self.img_np,ksize=(9,9),sigmaX=0,sigmaY=0)
        #self.img_np=cv2.bilateralFilter(src=self.img_np,d=7,sigmaColor=20,sigmaSpace=20)

        gain = 2.0
        saturationGain = 1.6
        self.img_np = np.clip(self.img_np * gain ,0.0,255.0)
        self.img_np = cv2.cvtColor(self.img_np, cv2.COLOR_BGR2HSV)
        self.img_np[:,:,1] = np.clip(self.img_np[:,:,1]*saturationGain ,0.0,255.0)

        self.img_np = cv2.cvtColor(self.img_np, cv2.COLOR_HSV2BGR)


        self.img_np=cv2.GaussianBlur(src=self.img_np,dst=self.img_np,ksize=(7,7),sigmaX=0,sigmaY=0)
        self.img_np=cv2.bilateralFilter(src=self.img_np,d=5,sigmaColor=20,sigmaSpace=20)



        
        # return buffer
        self.data_stream.QueueBuffer(buffer)
        
        self.ret_img = np.clip(self.img_np,0,255).astype(np.uint8)#this clip is not strictly needed.. i think
        cv2.imshow("Hello",cv2.resize(self.ret_img,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))
        cv2.waitKey(5)
        return self.ret_img
        #return cv2.resize(img_np,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR)

    def close_cam(self):
        print("Stopping acquisition...")
        self.remote_nodemap.FindNode("AcquisitionStop").Execute()
        self.remote_nodemap.FindNode("AcquisitionStop").WaitUntilDone()

        self.data_stream.StopAcquisition(ids_peak.AcquisitionStopMode_Default)

        # Remove buffers from any associated queue
        self.data_stream.Flush(ids_peak.DataStreamFlushMode_DiscardAll)

        for buffer in self.data_stream.AnnouncedBuffers():
            # Remove buffer from the transport layer
            self.data_stream.RevokeBuffer(buffer)

        # Unlock writeable nodes again
        self.remote_nodemap.FindNode("TLParamsLocked").SetValue(0)
        ids_peak.Library.Close()

    
    #***** interface to gaussian splatting *****


    def getnext(self) -> tuple[Tensor, dict]:
        frame = self.take_pic()
        #self.num_frames += 1
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.downsampling > 0.0 and self.downsampling != 1.0: 
            frame = cv2.resize(
                frame,
                (0, 0),
                fx=1 / self.downsampling,
                fy=1 / self.downsampling,
                interpolation=cv2.INTER_AREA,
            )
        image = torch.from_numpy(frame).permute(2, 0, 1).cuda().float() / 255.0
        info = {"is_test": False}
        #print("image shape:")
        #print(image.shape)
        return image, info

    def get_image_size(self):
        frame ,_= self.getnext()
        print("frame shape:")
        print(frame.shape[-2])
        print(frame.shape[-1])
        #self.num_frames -= 1
        return frame.shape[-2], frame.shape[-1]


    def stop(self) -> None:
        self.running = False
        print("BYEBYE")
        self.close_cam()

    def __len__(self):
        # Arbitrary large number as we don't know the length of a stream
        return 100_000_000  




if __name__ == "__main__":
    cam = IdsCam()

    while True:
        img = cam.take_pic()
        cv2.imshow("Hello",cv2.resize(img,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_LINEAR))
        if cv2.waitKey(100)== ord('q'):
            break


    cam.close_cam()