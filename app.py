from ultralytics import YOLO
import gradio as gr
import os

# Load the trained YOLO model
model = YOLO("best.pt")


# ---------------- IMAGE PREDICTION ----------------
def predict_image(image):
    results = model.predict(
        source=image,
        save=False,
        conf=0.5,
        boxes=True
    )

    if results and len(results) > 0:
        return results[0].plot()

    return image


# ---------------- VIDEO PREDICTION ----------------
def predict_video(video_path):

    # Run prediction on video
    results = model.predict(
        source=video_path,
        save=True,
        conf=0.5,
        boxes=True
    )

    if results and len(results) > 0:

        # Directory where YOLO saved output
        output_save_dir = results[0].save_dir

        # Find generated video file
        video_files = [
            f for f in os.listdir(output_save_dir)
            if f.endswith((".mp4", ".avi", ".mov", ".webm"))
        ]

        if video_files:
            final_output_video_path = os.path.join(
                output_save_dir,
                video_files[0]
            )

            return final_output_video_path

        else:
            return "Error: Predicted video file not found."

    return "Error: No prediction results were generated."


# ---------------- EXAMPLE FILES ----------------

# Example images
EXAMPLE_IMAGE_PATHS = [
    ["2155.jpg"],
    ["457.jpg"],
    ["614.jpg"]
]

# Example video
EXAMPLE_VIDEO_PATH = "Video2.mp4"


# ---------------- IMAGE INTERFACE ----------------
image_interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(
        type="numpy",
        label="Upload Image"
    ),
    outputs=gr.Image(
        type="numpy",
        label="Detected Image"
    ),
    title="YOLO Object Detection (Image)",
    description="Upload an image to detect objects using a custom YOLOv8 model.",
    examples=EXAMPLE_IMAGE_PATHS
)


# ---------------- VIDEO INTERFACE ----------------
video_interface = gr.Interface(
    fn=predict_video,
    inputs=gr.Video(
        label="Upload Video"
    ),
    outputs=gr.Video(
        label="Detected Video"
    ),
    title="YOLO Object Detection (Video)",
    description="Upload a video to detect objects using a custom YOLOv8 model.",
    examples=[[EXAMPLE_VIDEO_PATH]] if os.path.exists(EXAMPLE_VIDEO_PATH) else []
)


# ---------------- TABBED INTERFACE ----------------
demo = gr.TabbedInterface(
    [image_interface, video_interface],
    ["Image Detector", "Video Detector"]
)


# ---------------- LAUNCH APP ----------------
if __name__ == "__main__":
    demo.launch(debug=True)