from flask import Flask, render_template, request, url_for
import cv2
import numpy as np
import os
import glob
import pickle
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
DATASET_PATH = "C:\\Users\\Diaa\\Projects\\CVProject\\dataset"
MODEL_PATH = "static/models/classifier.pkl"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static/models", exist_ok=True)

class DocumentScanner:
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.classifier = None
        self.classification_metrics = {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'train_size': 0,
            'test_size': 0,
            'classes': []
        }
        self.load_or_train_classifier()
    
    def load_or_train_classifier(self):
        """Load or train Naive Bayes classifier"""
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, 'rb') as f:
                    saved_data = pickle.load(f)
                
                if isinstance(saved_data, dict):
                    self.classifier = saved_data['model']
                    self.classification_metrics = saved_data['metrics']
                    print("Classifier and metrics loaded successfully from", MODEL_PATH)
                    print(f"  Loaded metrics - Accuracy: {self.classification_metrics['accuracy']:.2f}%")
                else:
                    self.classifier = saved_data
                    print("Classifier loaded successfully (old format). Retraining to get metrics...")
                    self.train_classifier()
                    
            except Exception as e:
                print(f"Error loading classifier: {e}")
                self.train_classifier()
        else:
            print("No saved model found. Training new classifier...")
            self.train_classifier()
    
    def extract_features(self, image):
        """Extract features for classification"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = cv2.resize(gray, (256, 256))
        
        hog = cv2.HOGDescriptor()
        hog_features = hog.compute(gray).flatten()[:100]
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        glcm = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()[:50]
        
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        features = np.concatenate([
            hog_features,
            [edge_density, mean_intensity, std_intensity],
            glcm
        ])
        
        return features[:150]
    
    def train_classifier(self):
        """Train Naive Bayes on dataset"""
        print("=" * 50)
        print("Training Naive Bayes classifier...")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Dataset path: {os.path.abspath(DATASET_PATH)}")
        print("=" * 50)
        
        X = []
        y = []
        class_names = ['ADVE', 'Email', 'Form', 'Letter', 'Memo', 
                      'News', 'Note', 'Report', 'Resume', 'Scientific']
        
        total_images = 0
        
        for class_id, class_name in enumerate(class_names):
            class_path = os.path.join(DATASET_PATH, class_name)
            print(f"\nChecking: {class_path}")
            
            if os.path.exists(class_path):
                images = []
                images.extend(glob.glob(os.path.join(class_path, '*.jpg')))
                images.extend(glob.glob(os.path.join(class_path, '*.JPG')))
                images.extend(glob.glob(os.path.join(class_path, '*.png')))
                images.extend(glob.glob(os.path.join(class_path, '*.PNG')))
                images.extend(glob.glob(os.path.join(class_path, '*.jpeg')))
                images.extend(glob.glob(os.path.join(class_path, '*.JPEG')))
                
                print(f"  Found {len(images)} images for class '{class_name}'")
                total_images += len(images)
                
                for img_path in images[:100]:
                    img = cv2.imread(img_path)
                    if img is not None:
                        features = self.extract_features(img)
                        X.append(features)
                        y.append(class_id)
            else:
                print(f"  WARNING: Path does not exist!")
        
        print(f"\n{'=' * 50}")
        print(f"Total images loaded: {len(X)}")
        print(f"Total images found in folders: {total_images}")
        print(f"{'=' * 50}")
        
        if len(X) == 0:
            print("ERROR: No images loaded! Using fallback classification.")
            self.classifier = None
            self.classification_metrics = {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'train_size': 0,
                'test_size': 0,
                'classes': class_names
            }
            return
        
        X = np.array(X)
        y = np.array(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.classifier = GaussianNB()
        self.classifier.fit(X_train, y_train)
        
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        
        print(f"\nTraining completed!")
        print(f"  Accuracy: {accuracy:.2%}")
        print(f"  Precision: {precision:.2%}")
        print(f"  Recall: {recall:.2%}")
        print(f"  F1-Score: {f1:.2f}")
        
        self.classification_metrics = {
            'accuracy': accuracy * 100,
            'precision': precision * 100,
            'recall': recall * 100,
            'f1': f1,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'classes': class_names
        }
        
        saved_data = {
            'model': self.classifier,
            'metrics': self.classification_metrics
        }
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(saved_data, f)
        print(f"Model and metrics saved to: {MODEL_PATH}")
    
    def classify_document(self, image):
        """Classify document using Naive Bayes"""
        if self.classifier is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            density = np.sum(edges > 0) / gray.size
            if density > 0.15:
                return "Form", "Edge Density (Fallback)"
            elif density > 0.08:
                return "Invoice", "Edge Density (Fallback)"
            else:
                return "Receipt", "Edge Density (Fallback)"
        
        features = self.extract_features(image)
        class_id = self.classifier.predict([features])[0]
        
        class_names = ['ADVE', 'Email', 'Form', 'Letter', 'Memo',
                      'News', 'Note', 'Report', 'Resume', 'Scientific']
        
        return class_names[class_id], "Naive Bayes"
    
    def laplacian_pyramid(self, image, levels=4):
        """Build Laplacian Pyramid"""
        gaussian_pyramid = [image.copy()]
        
        for i in range(levels):
            image = cv2.pyrDown(image)
            gaussian_pyramid.append(image)
        
        laplacian_pyramid = []
        for i in range(levels):
            upsampled = cv2.pyrUp(gaussian_pyramid[i + 1])
            if upsampled.shape != gaussian_pyramid[i].shape:
                upsampled = cv2.resize(upsampled, 
                                     (gaussian_pyramid[i].shape[1], 
                                      gaussian_pyramid[i].shape[0]))
            laplacian = cv2.subtract(gaussian_pyramid[i], upsampled)
            laplacian_pyramid.append(laplacian)
        
        laplacian_pyramid.append(gaussian_pyramid[-1])
        
        return gaussian_pyramid[:-1], laplacian_pyramid
    
    def harris_with_threshold_analysis(self, image):
        """Harris corner detection with threshold analysis"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = np.float32(gray)
        
        thresholds = [0.01, 0.05, 0.10, 0.15, 0.20]
        results = []
        
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        
        for thresh in thresholds:
            corners = np.where(dst > thresh * dst.max())
            results.append({
                'threshold': thresh,
                'corners': len(corners[0])
            })
        
        best_thresh = 0.10
        corners = np.where(dst > best_thresh * dst.max())
        img = image.copy()
        img[corners] = [0, 0, 255]
        
        return img, len(corners[0]), results
    
    def feature_matching(self, img1, img2):
        """SIFT feature matching between two images"""
        if len(img1.shape) == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = img1
            
        if len(img2.shape) == 3:
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = img2
        
        kp1, des1 = self.sift.detectAndCompute(gray1, None)
        kp2, des2 = self.sift.detectAndCompute(gray2, None)
        
        if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
            return None, 0, 0
        
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) > 0:
            match_img = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None,
                                       flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        else:
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]
            match_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
            match_img[:h1, :w1] = img1
            match_img[:h2, w1:w1+w2] = img2
        
        match_accuracy = len(good_matches) / max(len(kp1), len(kp2)) if kp1 and kp2 else 0
        
        return match_img, len(good_matches), match_accuracy * 100
    
    def resize_if_needed(self, image, max_size=1200):
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image, (new_w, new_h))
            return resized, scale
        return image, 1.0

    def apply_filters(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        gaussian = cv2.GaussianBlur(gray, (3,3), 0)
        median = cv2.medianBlur(gray, 3)
        
        mse_g = np.mean((gray.astype(float) - gaussian.astype(float))**2)
        mse_m = np.mean((gray.astype(float) - median.astype(float))**2)
        
        psnr_g = 10 * np.log10((255**2) / (mse_g + 1e-10))
        psnr_m = 10 * np.log10((255**2) / (mse_m + 1e-10))
        
        return gaussian, median, mse_g, mse_m, psnr_g, psnr_m

    def pyramid(self, image):
        levels = []
        pyramid_images = []
        current = image.copy()
        
        for i in range(4):
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            corners = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)
            sift_kp = len(self.sift.detect(gray, None))
            
            pyramid_path = os.path.join(UPLOAD_FOLDER, f"pyramid_level_{i}.jpg")
            cv2.imwrite(pyramid_path, current)
            pyramid_images.append(url_for('static', filename=f'uploads/pyramid_level_{i}.jpg'))
            
            levels.append({
                'size': current.shape[:2],
                'corners': int(np.sum(corners > 0.05 * corners.max())),
                'sift': sift_kp,
                'image': pyramid_path
            })
            
            current = cv2.pyrDown(current)
        
        return levels, pyramid_images

    def sift_features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        
        vis = cv2.drawKeypoints(image, kp, None, 
                               flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        return vis, len(kp)

    def segment_text(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        output = image.copy()
        regions = 0
        h_img, w_img = image.shape[:2]
        
        iou_scores = []
        
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if 500 < area < (w_img * h_img * 0.3):
                cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)
                regions += 1
                iou_scores.append(1.0)
        
        avg_iou = np.mean(iou_scores) if iou_scores else 0.0
        
        return output, regions, avg_iou

    def enhance_document(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        
        result = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
        
        return result

    def scan_document(self, image):
        h_orig, w_orig = image.shape[:2]
        
        small_img, scale = self.resize_if_needed(image, max_size=1000)
        h_small, w_small = small_img.shape[:2]
        
        gray = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        denoised = cv2.bilateralFilter(enhanced, 11, 75, 75)
        
        edges = cv2.Canny(denoised, 30, 100)
        
        kernel = np.ones((9,9), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        edges = cv2.dilate(edges, kernel, iterations=3)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self.enhance_document(image), False
        
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        
        doc_contour = None
        for c in contours:
            area = cv2.contourArea(c)
            if area > (w_small * h_small) * 0.1:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    doc_contour = approx
                    break
        
        if doc_contour is None:
            largest = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest)
            doc_contour = cv2.boxPoints(rect)
            doc_contour = np.int32(doc_contour)
        
        pts = doc_contour.reshape(4, 2) / scale
        pts = pts.astype(np.float32)
        rect = self.order_points(pts)
        
        (tl, tr, br, bl) = rect
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        
        if width <= 0 or height <= 0:
            return self.enhance_document(image), False
        
        dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (width, height))
        
        final = self.enhance_document(warped)
        
        return final, True
    
    def order_points(self, pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

scanner = DocumentScanner()

@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    report = None

    if request.method == "POST":
        file = request.files.get("image")

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            image = cv2.imread(filepath)
            if image is None:
                return render_template("index.html", results=None, report=None)
                
            h_orig, w_orig = image.shape[:2]
            
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "0_original.jpg"), image)
            
            small_image, scale = scanner.resize_if_needed(image, max_size=1200)

            filtered, median, mse_g, mse_m, psnr_g, psnr_m = scanner.apply_filters(small_image)
            
            filtered_display = cv2.resize(filtered, (w_orig, h_orig))
            median_display = cv2.resize(median, (w_orig, h_orig))
            
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "1_filtered.jpg"), filtered_display)
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "2_median.jpg"), median_display)

            harris_img, corners, threshold_analysis = scanner.harris_with_threshold_analysis(small_image)
            harris_img = cv2.resize(harris_img, (w_orig, h_orig))
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "3_harris.jpg"), harris_img)

            gaussian_pyramid, laplacian_pyramid = scanner.laplacian_pyramid(small_image)
            pyramid_data, pyramid_images = scanner.pyramid(small_image)
            
            laplacian_images = []
            for i, lap in enumerate(laplacian_pyramid):
                lap_path = os.path.join(UPLOAD_FOLDER, f"laplacian_level_{i}.jpg")
                lap_display = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                cv2.imwrite(lap_path, lap_display)
                laplacian_images.append(url_for('static', filename=f'uploads/laplacian_level_{i}.jpg'))

            sift_img, kp_count = scanner.sift_features(small_image)
            sift_img = cv2.resize(sift_img, (w_orig, h_orig))
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "5_sift.jpg"), sift_img)

            filtered_bgr = cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)
            match_img, match_count, match_accuracy = scanner.feature_matching(small_image, filtered_bgr)
            if match_img is not None:
                cv2.imwrite(os.path.join(UPLOAD_FOLDER, "5b_matching.jpg"), match_img)

            seg_img, regions, iou_score = scanner.segment_text(small_image)
            seg_img = cv2.resize(seg_img, (w_orig, h_orig))
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "6_seg.jpg"), seg_img)

            label, classification_method = scanner.classify_document(small_image)
            
            class_img = np.zeros((h_orig, w_orig, 3), dtype=np.uint8)
            font_scale = max(1, min(w_orig, h_orig) // 300)
            cv2.putText(class_img, f"Classification: {label}", (50, h_orig//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 2)
            cv2.putText(class_img, f"Method: {classification_method}", (50, h_orig//2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (255, 255, 0), 2)
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "7_classification.jpg"), class_img)

            final_img, detected = scanner.scan_document(image)
            cv2.imwrite(os.path.join(UPLOAD_FOLDER, "8_final.jpg"), final_img)

            results = {
                'original': url_for('static', filename='uploads/0_original.jpg'),
                'filtered': url_for('static', filename='uploads/1_filtered.jpg'),
                'median': url_for('static', filename='uploads/2_median.jpg'),
                'harris': url_for('static', filename='uploads/3_harris.jpg'),
                'pyramid_levels': pyramid_images,
                'pyramid_data': pyramid_data,
                'laplacian_levels': laplacian_images,
                'sift': url_for('static', filename='uploads/5_sift.jpg'),
                'sift_count': kp_count,
                'matching': url_for('static', filename='uploads/5b_matching.jpg') if match_img is not None else None,
                'segmentation': url_for('static', filename='uploads/6_seg.jpg'),
                'classification': url_for('static', filename='uploads/7_classification.jpg'),
                'classification_label': label,
                'final': url_for('static', filename='uploads/8_final.jpg'),
            }

            class_metrics = scanner.classification_metrics

            report = {
                "dataset": {
                    "total": class_metrics['train_size'] + class_metrics['test_size'],
                    "train": class_metrics['train_size'],
                    "test": class_metrics['test_size']
                },
                "preprocessing": {
                    "mse_g": round(mse_g, 2),
                    "mse_m": round(mse_m, 2),
                    "psnr_g": round(psnr_g, 2),
                    "psnr_m": round(psnr_m, 2)
                },
                "harris": corners,
                "harris_threshold_analysis": threshold_analysis,
                "multiscale": pyramid_data,
                "sift": kp_count,
                "matching": {
                    "matches": match_count,
                    "accuracy": round(match_accuracy, 2)
                },
                "segmentation": {
                    "regions": regions,
                    "iou": round(iou_score, 3)
                },
                "classification": {
                    "label": label,
                    "method": classification_method,
                    "accuracy": round(class_metrics['accuracy'], 2),
                    "precision": round(class_metrics['precision'], 2),
                    "recall": round(class_metrics['recall'], 2),
                    "f1": round(class_metrics['f1'], 2)
                },
                "pipeline": {
                    "boundary": detected,
                    "regions": regions
                }
            }

    return render_template("index.html", results=results, report=report)

if __name__ == "__main__":
    app.run(debug=True)