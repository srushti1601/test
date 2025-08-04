
from flask import Flask, request, jsonify
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import io
import os
import base64
from flask_restful import Resource
from logger import setup_logger
import ctypes
import ctypes.wintypes
import platform
import ctypes.util


logger = setup_logger("Truck_Trigger")


def trim_memory():
    """
    Trims the memory of the current process.
    On Linux, it uses malloc_trim from libc.
    On Windows, it uses SetProcessWorkingSetSize to reduce the working set.
    """
    system = platform.system()
    print("@@@@@@@@@@@@@@@@@@@@@@@@",system)
    try:
        if system=="Linux":
            libc_path = ctypes.util.find_library("c")  # Correct way to find libc
            if libc_path:
                libc = ctypes.CDLL(libc_path)
                malloc_trim = libc.malloc_trim
                malloc_trim.argtypes = [ctypes.c_int]
                malloc_trim.restype = ctypes.c_int
                result = malloc_trim(0)  # Release unused memory
                if result == 1:
                    logger.info("Memory successfully trimmed using malloc_trim on Linux.")
                else:
                    logger.warning("malloc_trim was called but did not trim any memory.")
            else:
                logger.warning("libc not found on Linux system.")
            
        else:
            print("inside windows")
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            SetProcessWorkingSetSize = ctypes.windll.kernel32.SetProcessWorkingSetSize
            SetProcessWorkingSetSize.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.c_size_t,
                ctypes.c_size_t
            ]
            SetProcessWorkingSetSize.restype = ctypes.wintypes.BOOL
            MIN_WORKING_SET_SIZE = ctypes.c_size_t(-1)
            MAX_WORKING_SET_SIZE = ctypes.c_size_t(-1)
            result = SetProcessWorkingSetSize(
                handle, MIN_WORKING_SET_SIZE, MAX_WORKING_SET_SIZE)
            if result:
                logger.info(
                    "Memory successfully trimmed using SetProcessWorkingSetSize.")
            else:
                logger.warning("SetProcessWorkingSetSize failed to trim memory.")
    except Exception as e:
        logger.warning(f"Failed to trim memory on Windows: {e}")


MODEL_PATH = os.path.abspath("./model/best_01_08.onnx")
CONFIDENCE_THRESHOLD = 0.8

session = ort.InferenceSession(MODEL_PATH)

input_details = session.get_inputs()[0]
input_shape = input_details.shape
input_height, input_width = input_shape[2], input_shape[3]

class_names = {0: 'Truck'}
truck_classes = ['Truck']

logger.info(f"Model loaded successfully")


def preprocess_image(image, target_size):
    """Preprocess image for ONNX model inference"""
    h, w = image.shape[:2]
    scale = min(target_size[0] / h, target_size[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(image, (new_w, new_h))

    padded = np.full((target_size[0], target_size[1], 3), 114, dtype=np.uint8)

    # Calculate padding offsets
    pad_h = (target_size[0] - new_h) // 2
    pad_w = (target_size[1] - new_w) // 2

    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    # Convert to RGB and normalize
    padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    padded = padded.astype(np.float32) / 255.0

    # Change from HWC to CHW format
    padded = np.transpose(padded, (2, 0, 1))

    # Add batch dimension
    padded = np.expand_dims(padded, axis=0)

    return padded, scale, pad_h, pad_w


def postprocess_output(outputs, original_shape, scale, pad_h, pad_w, conf_threshold=0.5):
    """Post-process ONNX model output to extract detections"""
    try:
        predictions = outputs[0]
        if len(predictions.shape) == 3:
            predictions = predictions[0]

        # Handle different output formats
        if predictions.shape[0] > predictions.shape[1]:
            pass
        else:
            predictions = predictions.T

        detections = []

        for detection in predictions:
            if len(detection) < 5:
                continue

            # Extract bbox coordinates
            x_center, y_center, width, height = detection[:4]

            # Handle different confidence formats
            if len(detection) == 5:
                confidence = detection[4]
                class_id = 0
            else:
                obj_confidence = detection[4]
                class_scores = detection[5:]

                if len(class_scores) == 0:
                    confidence = obj_confidence
                    class_id = 0
                else:
                    class_id = np.argmax(class_scores)
                    class_confidence = class_scores[class_id] * obj_confidence
                    confidence = class_confidence

            if confidence > conf_threshold:
                # Convert from center format to corner format
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2

                # Scale back to original image coordinates
                x1 = (x1 - pad_w) / scale
                y1 = (y1 - pad_h) / scale
                x2 = (x2 - pad_w) / scale
                y2 = (y2 - pad_h) / scale

                # Clip to image boundaries
                x1 = max(0, min(x1, original_shape[1]))
                y1 = max(0, min(y1, original_shape[0]))
                x2 = max(0, min(x2, original_shape[1]))
                y2 = max(0, min(y2, original_shape[0]))

                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(confidence),
                    'class_id': int(class_id),
                    'class_name': class_names.get(class_id, f'class_{class_id}')
                })

        return detections

    except Exception as e:
        logger.error(f"Error in postprocess_output: {e}")
        return []


class Test(Resource):
    def get(self):
        return f"Working! Your application is working!!"


class TriggerOnnx(Resource):
    def post(self):
        try:
            data = request.get_json()

            # Extract data
            base64_image = data.get('image')
            vehicle_number = data.get('vehicle_number')

            # Get form data
            # base64_image = request.form.get('image')
            # vehicle_number = request.form.get('vehicle_number')

            # Validate inputs
            if not base64_image:
                logger.error(
                    {'trigger': 0, 'error': 'No base64 image provided'})
                return {'trigger': 0, 'error': 'No base64 image provided'}, 400

            if not vehicle_number:
                logger.error(
                    {'trigger': 0, 'error': 'No vehicle number provided'})
                return {'trigger': 0, 'error': 'No vehicle number provided'}, 400

            # Decode base64 image
            try:
                # Remove data URL prefix if present
                if ',' in base64_image:
                    base64_image = base64_image.split(',')[1]

                image_bytes = base64.b64decode(base64_image)
                image = Image.open(io.BytesIO(image_bytes))
                image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            except Exception as e:
                logger.error(
                    {'trigger': 0, 'error': f'Invalid base64 image: {str(e)}'})
                return {'trigger': 0, 'error': f'Invalid base64 image: {str(e)}'}, 400

            logger.info(f"Processing vehicle: {vehicle_number}")

            # Preprocess image for ONNX model
            preprocessed_image, scale, pad_h, pad_w = preprocess_image(
                image_cv, (input_height, input_width)
            )

            # Run inference
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: preprocessed_image})

            # Post-process outputs
            detections = postprocess_output(
                outputs, image_cv.shape, scale, pad_h, pad_w,
                conf_threshold=CONFIDENCE_THRESHOLD
            )

            # Check for truck detections
            for detection in detections:
                class_name = detection['class_name']
                confidence = detection['confidence']

                if any(truck_class in class_name for truck_class in truck_classes) and confidence > CONFIDENCE_THRESHOLD:
                    logger.info({
                        'trigger': 1,
                        'vehicle_number': vehicle_number,
                    })
                    return {
                        'trigger': 1,
                        'vehicle_number': vehicle_number,
                    }
            logger.info({
                'trigger': 0,
                'vehicle_number': vehicle_number,
            })
            return {
                'trigger': 0,
                'vehicle_number': vehicle_number,
            }

        except Exception as e:
            logger.error(f"Error: {e}")
            return {'trigger': 0, 'error': str(e)}, 500

        finally:
            trim_memory()
