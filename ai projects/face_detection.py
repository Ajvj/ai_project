import cv2

# Load Haar Cascade model correctly
haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

#video_path="check.mp4" (please if you want to use video change this path to your video path)
#cam = cv2.VideoCapture(video_path)
cam = cv2.VideoCapture(0)

# Check if camera is opened successfully
if not cam.isOpened():
    print("Error: Could not access the camera.")
    exit()

while True:
    # Capture frame-by-frame
    ret, img = cam.read()

    # Ensure frame is read properly
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    # Convert image to grayscale
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = haar_cascade.detectMultiScale(grayImg, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))

    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (250, 255, 255), 2)

    # Show the result in a window
    cv2.imshow("Face Detection", img)

    # Exit on pressing 'ESC' key (27)
    key = cv2.waitKey(10)
    print(key)
    if key == 27:
        break

# Release the camera and close all windows
cam.release()
cv2.destroyAllWindows()
