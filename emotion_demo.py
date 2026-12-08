import os
import cv2
from fer import FER
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import threading
from collections import Counter
import csv
import matplotlib.pyplot as plt

detector = FER(mtcnn=True)

def select_file():
    path = filedialog.askopenfilename(
        title="Select Image or Video",
        filetypes=[("Media files", "*.jpg *.jpeg *.png *.mp4 *.avi *.mov")]
    )
    if path:
        if path.lower().endswith(('.png', '.jpg', '.jpeg')):
            threading.Thread(target=process_image, args=(path,)).start()
        elif path.lower().endswith(('.mp4', '.avi', '.mov')):
            threading.Thread(target=process_video, args=(path,)).start()
        else:
            messagebox.showerror("Error", "Unsupported file type!")

def live_camera():
    threading.Thread(target=process_video, args=(0,)).start()

def process_image(path):
    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = detector.detect_emotions(img_rgb)
    if not result:
        messagebox.showinfo("No Face Detected", "No faces were detected in the image.")
        show_image(img_rgb)
        return
    for face in result:
        x, y, w, h = face['box']
        dominant_emotion = max(face['emotions'], key=face['emotions'].get)
        cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(img_rgb, dominant_emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    show_image(img_rgb)
    emotions = result[0]['emotions']
    plt.figure(figsize=(6, 3))
    plt.bar(emotions.keys(), emotions.values(), color='skyblue')
    plt.title("Emotion Probabilities")
    plt.show()

def process_video(source):
    cap = cv2.VideoCapture(source)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect_emotions(frame_rgb)
        for face in result:
            x, y, w, h = face['box']
            dominant_emotion = max(face['emotions'], key=face['emotions'].get)
            cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame_rgb, dominant_emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Emotion Detection', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def process_dataset(folder_path):
    emotion_counter = Counter()
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        messagebox.showwarning("No Images", "No image files found in folder!")
        return
    results_list = []
    for img_file in images:
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = detector.detect_emotions(img_rgb)
        if result:
            dominant_emotion = max(result[0]['emotions'], key=result[0]['emotions'].get)
            emotion_counter[dominant_emotion] += 1
            results_list.append((img_file, dominant_emotion))
        else:
            results_list.append((img_file, "No face detected"))
    emotions = list(emotion_counter.keys())
    counts = list(emotion_counter.values())
    plt.figure(figsize=(8, 4))
    plt.bar(emotions, counts, color='skyblue')
    plt.title("Dataset Emotion Statistics")
    plt.ylabel("Number of Images")
    plt.show()
    csv_path = os.path.join(folder_path, "dataset_emotion_results.csv")
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Dominant Emotion"])
        for row in results_list:
            writer.writerow(row)
    messagebox.showinfo("CSV Saved", f"Results saved to {csv_path}")

def show_image(img_rgb):
    max_width = 600
    max_height = 400
    img_pil = Image.fromarray(img_rgb)
    w, h = img_pil.size
    ratio = min(max_width/w, max_height/h)
    new_size = (int(w*ratio), int(h*ratio))
    img_pil = img_pil.resize(new_size, Image.Resampling.LANCZOS)
    img_tk = ImageTk.PhotoImage(img_pil)
    panel.config(image=img_tk)
    panel.image = img_tk

root = tk.Tk()
root.title("Complete Emotion Detection Demo")
root.geometry("700x500")
tk.Label(root, text="Emotion Detection Demo", font=("Arial", 18)).pack(pady=10)
tk.Button(root, text="Select Image/Video", command=select_file, width=30, height=2).pack(pady=5)
tk.Button(root, text="Live Camera Detection", command=live_camera, width=30, height=2).pack(pady=5)
tk.Button(root, text="Select Dataset Folder", command=lambda: process_dataset(filedialog.askdirectory()), width=30, height=2).pack(pady=5)
panel = tk.Label(root)
panel.pack(pady=10)
tk.Label(root,
         text="Instructions:\n- Press 'q' to exit video/live window\n- For images, bar chart shows emotion probabilities\n- For dataset, bar chart shows emotion counts and CSV is saved",
         font=("Arial", 10)).pack(pady=5)
root.mainloop()
