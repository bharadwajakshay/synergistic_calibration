import torch
from utils import *

# class : Class No

Bicycle = 2
Car = 7
Motorcycle = 14
Person = 15

offset = 4

def imshow_components(labels):
    # Map component labels to hue val
    label_hue = np.uint8(179*labels/np.max(labels))
    blank_ch = 255*np.ones_like(label_hue)
    labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])

    # cvt to BGR for display
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)

    # set bg label to black
    labeled_img[label_hue==0] = 0

    cv2.imshow('labeled.png', labeled_img)
    cv2.waitKey()

def selectClass(image,category):
    empytImage = np.zeros(image.shape,dtype=np.uint8)
    carIdx = np.where(image==category) 
    carIMage = empytImage
    carIMage[carIdx] = 255

    
    # get connected points 
    retVal = cv2.connectedComponentsWithStats(carIMage)
    centroids = retVal[3].astype(np.int)
    label = retVal[1]
    stats = retVal[2]

    filtCentroids = []

    # filtering the centroids
    # if the starting point of the class == 0,0 consider it as background
    for idx in range(0,len(centroids)):
        # Check if this is a background pixel
        if not(stats[idx][0] == 0 and stats[idx][1] == 0):
            #make sure the area of the pixed is more than 1000 pixels
            if (stats[idx][-1]>256):
                filtCentroids.append(centroids[idx])

    return(label, filtCentroids)

def plotCentroids(image, centroids, category):

    # Convert the binary image into a BGR image
    #image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # select the color
    if category == Bicycle:
        color = (255,0,156)
        label = "Bicycle"
    elif category == Car:
        color = (0,0,255)
        label = "Car"
    elif category == Motorcycle:
        color = (124,152,8)
        label = "Motorcycle"
    else:
        color = (255,0,255)
        label = "Person"


    for idx in range(0,len(centroids)):
        centroid = (centroids[idx][0],centroids[idx][1])
        image = cv2.circle(image, centroid, 4, color,thickness=-4)
        image = cv2.putText(image, label, org=(centroids[idx][0]+offset,centroids[idx][1]+offset),fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=1, color=color)

    '''
    cv2.imshow('segments', image)
    cv2.waitKey(0)
    '''
    return(image)


class SegmentImage:
    def __init__(self, device='cuda:0'):
        # 1. Store device so we can use it later
        self.device = torch.device(device)
        
        # Load model
        self.model = torch.hub.load('hustvl/yolop', 'yolop', pretrained=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Pre-define constants for normalization (on GPU to save time)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).to(self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).to(self.device).view(1, 3, 1, 1)

    def preprocess(self, img):
        """
        Custom preprocessing for YOLOP: Resize to 640x640 with Padding (Letterbox)
        """
        img_size = 640
        h0, w0 = img.shape[:2]
        r = img_size / max(h0, w0)

        # A. Resize while maintaining aspect ratio
        if r != 1:
            img = cv2.resize(img, (int(w0 * r), int(h0 * r)), interpolation=cv2.INTER_LINEAR)

        # B. Letterbox Padding (Add gray pixels to make it square)
        h, w = img.shape[:2]
        pad_h = img_size - h
        pad_w = img_size - w
        # Pad evenly on top/bottom and left/right
        top, bottom = int(pad_h // 2), int(pad_h - (pad_h // 2))
        left, right = int(pad_w // 2), int(pad_w - (pad_w // 2))
        
        # 114 is the standard gray padding value for YOLO
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        return img

    def down_sample_n_segment(self, image):
        """
        Args:
            image: input image in BGR format (loaded via cv2.imread)
        """
        # 1. Run custom resize/pad
        image = self.preprocess(image)

        # 2. Convert BGR -> RGB and HWC -> CHW
        # transforms.ToTensor() expects RGB, but OpenCV gives BGR.
        # It's faster to do this in numpy before moving to Tensor.
        image = image[:, :, ::-1].transpose(2, 0, 1) 
        
        # 3. Create Tensor and Move to Device
        image = np.ascontiguousarray(image)
        image_tensor = torch.from_numpy(image).to(self.device)
        image_tensor = image_tensor.float() / 255.0

        # 4. Add Batch Dimension (3, 640, 640) -> (1, 3, 640, 640)
        if image_tensor.ndimension() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        # 5. Normalize (using pre-calculated tensors)
        image_tensor = (image_tensor - self.mean) / self.std

        # 6. Inference
        with torch.no_grad():
            det_out, da_seg_out, ll_seg_out = self.model(image_tensor)
            
        return det_out, da_seg_out, ll_seg_out
    
    def segment(self, image):
        """
        Feeds the image at ORIGINAL resolution, only adding necessary padding
        to satisfy the stride=32 constraint.
        """
        h, w = image.shape[:2]
        
        # 1. Calculate how much padding is needed to reach a multiple of 32
        stride = 32
        # If w is 1920, 1920 % 32 is 0 (pad_w = 0)
        # If h is 1080, 1080 % 32 is 24, so we need 32 - 24 = 8 pixels of padding
        pad_h = (stride - (h % stride)) % stride
        pad_w = (stride - (w % stride)) % stride

        # 2. Add the padding (Right and Bottom only)
        # We use 114 (gray) or 0 (black) for padding
        padded_img = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, 
                                        cv2.BORDER_CONSTANT, value=(114, 114, 114))

        # 3. Preprocessing (Standard Normalization)
        # Convert BGR -> RGB
        img_in = padded_img[:, :, ::-1].transpose(2, 0, 1)
        img_in = np.ascontiguousarray(img_in)
        
        # Convert to Tensor
        img_tensor = torch.from_numpy(img_in).to(self.device)
        img_tensor = img_tensor.float() / 255.0
        
        # Normalize
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)
            
        img_tensor = (img_tensor - self.mean) / self.std

        # 4. Inference
        with torch.no_grad():
            det_out, da_seg_out, ll_seg_out = self.model(img_tensor)

        # 5. Remove Padding from Output (Optional but recommended)
        # The output maps will include the padded area. You usually slice it off.
        # Note: Seg output is usually same size as input (or resized).
        # If output is 1:1 with input, slice it:
        # valid_output = output[:, :, :h, :w]
            
        return det_out, da_seg_out, ll_seg_out
    
def processImage(imageFilename, seqID, mode):

    # Get semantic segmentation network
    segImgNetwork = torch.hub.load('pytorch/vision:v0.9.0', 'deeplabv3_resnet101', pretrained=True)
    segImgNetwork.eval()
    # send the model to cuda
    segImgNetwork.to('cuda')

    __, __, srcClrImg = readimgfromfilePIL(imageFilename)

    imgTensorPreProc = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    normalizedImageTensor = imgTensorPreProc(srcClrImg)

    if mode:
        srcClrImg.save('.Debug/images/Original_image_'+str(seqID)+'.png',"PNG")
        
    normalizedImageTensor = normalizedImageTensor.unsqueeze(0)
    # send image to cuda
    normalizedImageTensor = normalizedImageTensor.to('cuda')
        
    with torch.no_grad():
        output = segImgNetwork(normalizedImageTensor)['out'][0]
        # output consists of both [out] and [aux]

        
    prediction = output.argmax(0)

        
    # Plot semantic segmentation
    # color the image
    palette = torch.tensor([2 ** 25 - 1, 2 ** 15 - 1, 2 ** 21 - 1])
    colors = torch.as_tensor([i for i in range(21)])[:, None] * palette
    colors = (colors % 255).numpy().astype("uint8")

    # plotting the semantic segmentation results
    plot = Image.fromarray(prediction.byte().cpu().numpy()).resize(srcClrImg.size)
    plot.putpalette(colors)
        
    plot.save('ImgSegmentation/SegmentedPointCloud.png')

    # write the output to file 
    prediction = prediction.byte().cpu().numpy()
    np.savetxt('prediction.txt',prediction)

    # Get centroid for the categories

    labelBicycle, centroidBicycle = selectClass(prediction, Bicycle)
    labelCar, centroidCar = selectClass(prediction, Car)
    labelMotorcycle, centroidMotorcycle = selectClass(prediction, Motorcycle)
    labelPerson, centroidPerson = selectClass(prediction, Person)

    # Plot the centroids
    semanticImage = cv2.imread('ImgSegmentation/SegmentedPointCloud.png')

    """
    cv2.imshow('Semantic Image',semanticImage)
    cv2.waitKey(0)
    """
    semanticImage = plotCentroids(semanticImage, centroidBicycle, Bicycle)
    semanticImage = plotCentroids(semanticImage, centroidCar, Car)
    semanticImage = plotCentroids(semanticImage, centroidMotorcycle, Motorcycle)
    semanticImage = plotCentroids(semanticImage, centroidPerson, Person)

    if mode:
        cv2.imwrite('.Debug/images/Semantic_Image_with_Centroid_'+str(seqID)+'.png',semanticImage)
 

    return(semanticImage, prediction, [[centroidBicycle, Bicycle],[centroidCar, Car],[centroidMotorcycle, Motorcycle],[centroidPerson, Person]],np.array(srcClrImg))
  
