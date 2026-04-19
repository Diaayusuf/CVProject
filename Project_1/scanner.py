import cv2
import numpy as np

class DocumentScanner:
    def __init__(self):
        self.sift = cv2.SIFT_create()

    def process(self, image_path):
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        results = []

        # 1. Gaussian + Median
        gaussian = cv2.GaussianBlur(gray,(5,5),1)
        median = cv2.medianBlur(gray,5)

        cv2.imwrite("static/uploads/1_gaussian.jpg", gaussian)
        cv2.imwrite("static/uploads/1_median.jpg", median)

        results.append(("Gaussian Filter", "static/uploads/1_gaussian.jpg"))
        results.append(("Median Filter", "static/uploads/1_median.jpg"))

        # 2. Harris
        harris = cv2.cornerHarris(np.float32(gray),2,3,0.04)
        vis = image.copy()
        vis[harris > 0.01*harris.max()] = [0,0,255]

        cv2.imwrite("static/uploads/2_harris.jpg", vis)
        results.append(("Harris Corners", "static/uploads/2_harris.jpg"))

        # 3. Pyramid
        down = cv2.pyrDown(image)
        cv2.imwrite("static/uploads/3_pyramid.jpg", down)
        results.append(("Pyramid", "static/uploads/3_pyramid.jpg"))

        # 4. SIFT
        kp,_ = self.sift.detectAndCompute(gray,None)
        sift_img = cv2.drawKeypoints(image,kp,None)
        cv2.imwrite("static/uploads/4_sift.jpg", sift_img)
        results.append(("SIFT Features", "static/uploads/4_sift.jpg"))

        # 5. Segmentation
        Z = image.reshape((-1,3))
        Z = np.float32(Z)
        _,labels,centers = cv2.kmeans(Z,3,None,
            (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,0.2),
            10,cv2.KMEANS_RANDOM_CENTERS)

        centers = np.uint8(centers)
        seg = centers[labels.flatten()].reshape(image.shape)

        overlay = cv2.addWeighted(image,0.7,seg,0.3,0)
        cv2.imwrite("static/uploads/5_seg.jpg", overlay)
        results.append(("Segmentation", "static/uploads/5_seg.jpg"))

        # 6. Classification (simple)
        variance = cv2.Laplacian(gray,cv2.CV_64F).var()
        label = "Sharp" if variance > 100 else "Blurry"

        class_img = image.copy()
        cv2.putText(class_img,label,(20,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        cv2.imwrite("static/uploads/6_class.jpg", class_img)
        results.append(("Classification", "static/uploads/6_class.jpg"))

        # 7. Final
        final = cv2.adaptiveThreshold(
            gray,255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,11,2
        )

        cv2.imwrite("static/uploads/7_final.jpg", final)

        return results, "static/uploads/7_final.jpg"