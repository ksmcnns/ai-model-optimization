import cv2
import numpy as np
import tensorflow as tf

# Path to the quantized TFLite model
tflite_model_path = r'C:\Users\ksmcn\PycharmProjects\modelConverter\model.tflite'

# Load the TFLite model
interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
print(input_details)
output_details = interpreter.get_output_details()
print(output_details)

# Model input size (assume [1, 640, 640, 3])
input_shape = input_details[0]['shape']
print(input_shape)
input_height, input_width = input_shape[1], input_shape[2]
print(input_height)
print(input_width)


# Open webcam
cap = cv2.VideoCapture(0)  # Use 0 for the default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting webcam test... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Preprocess the frame
    img = cv2.resize(frame, (input_width, input_height))  # Resize to model input size
    img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
    img = np.expand_dims(img, axis=0)  # Add batch dimension

    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], img)

    # Run inference
    interpreter.invoke()

    # Get output tensor
    output_data = interpreter.get_tensor(output_details[0]['index'])

    # Process the results (update this logic based on your model's output format)
    for detection in output_data[0]:
        x1, y1, x2, y2, score, class_id = detection[:6]
        if score > 0.5:  # Confidence threshold
            x1 = int(x1 * frame.shape[1])  # Scale to original frame width
            y1 = int(y1 * frame.shape[0])  # Scale to original frame height
            x2 = int(x2 * frame.shape[1])
            y2 = int(y2 * frame.shape[0])
            label = f"Class {int(class_id)}: {score:.2f}"

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display the frame
    cv2.imshow("TFLite Webcam Test", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
