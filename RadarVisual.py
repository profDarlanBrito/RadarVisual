
# VSCODE
# python -m venv my_env
# my_env\Scripts\Activate.ps1
# pip install opencv-python
# pip install opencv-contrib-python
# pip install --upgrade imutils
# pip install ultralytics --> demora muito pra baixar
# C:\Users\Aluno\AppData\Roaming\Code\User\settings.json --> add: "python.defaultInterpreterPath": "C:\\Users\\Aluno\\Documents\\Vini\\.venv\\Scripts\\python.exe"

# import the necessary packages # https://pyimagesearch.com/2018/07/30/opencv-object-tracking/
from imutils.video import FPS
from ultralytics import YOLO
import imutils
import cv2
import threading

def main():

    video_path = "C:/Users/Aluno/Documents/Vini/Carros2.mp4"
    vs = cv2.VideoCapture(video_path)
    fps = FPS().start()

    (grabbed, firstFrame) = vs.read()
    if not grabbed:
        print("Error ao capturar o video")
    else:
        firstFrame = imutils.resize(firstFrame, width=1000)
        initBB = yoloAlgorithm(firstFrame)

        thread1 = threading.Thread(target=trakerInstance(vs, fps, initBB[0], firstFrame, 1))
        thread2 = threading.Thread(target=trakerInstance(vs, fps, initBB[1], firstFrame, 2))

        thread1.start()
        thread2.start()

        thread1.join()
        thread2.join()

    vs.release()

def trakerInstance(vs, fps, initBB, firstFrame, id):
    tracker = cv2.TrackerCSRT_create()
    tracker.init(firstFrame, initBB)

    while True:

        (grabbed, frame) = vs.read()

        if not grabbed:
            print("Error ao capturar o frame")
            break

        frame = imutils.resize(frame, width=1000)
        (H, W) = frame.shape[:2]

        if initBB is not None:

            (success, box) = tracker.update(frame)

            if box[1] > H - 50:
                break

            if success:
                (x, y, w, h) = [int(v) for v in box]
                cv2.rectangle(frame, (x, y), (x + w, y + h),
                    (0, 255, 0), 3)

                fps.update()
                fps.stop()

                info = [
                ("Tracker", tracker),
                ("Success", "Yes" if success else "No"),
                ("FPS", "{:.2f}".format(fps.fps())),
                ]

                for (i, (k, v)) in enumerate(info):
                    text = "{}: {}".format(k, v)
                    cv2.putText(frame, text, (10, H - ((i * 20) + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        windowName = "car " + str(id)

        print(id)

        cv2.imshow(windowName, frame)
        cv2.waitKey(1) & 0xFF

def yoloAlgorithm(img):

    model = YOLO("yolov8n.pt")  # Você pode mudar para 'yolov8s.pt', 'yolov8m.pt' etc.

    # Carrega a imagem
    # img_path = "C:/Users/Aluno/Documents/Vini/carsPhoto3.png"
    # img = cv2.imread(img_path)


    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model.predict(source=img, show=True, conf=0.3)

    boxes = results[0].boxes
    names = model.names

    results[0].plot()

    vehicle_count = 0
    print("Coordenadas dos veículos detectados no formato initBB=(x, y, largura, altura):")

    initBBVector = []
    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        conf = float(box.conf[0])

        if cls_name in ["car", "bus", "truck", "motorbike"] and conf > 0.3:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            largura = x2 - x1
            altura = y2 - y1
            initBB = (x1, y1, largura, altura)
            initBBVector.append(initBB)

            # Recorta usando initBB
            cropped = img_rgb[y1:y1+altura, x1:x1+largura]

            if cropped.size == 0:
                continue

            vehicle_count += 1

            print(f"{vehicle_count}. {cls_name.capitalize()} - Confiança: {conf:.2f} - initBB: {initBB}")

    return initBBVector

if __name__ == "__main__":
    main()

