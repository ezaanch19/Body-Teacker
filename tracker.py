"""
Hand, Finger and Eye Tracker
============================
A beginner-friendly program that opens your webcam and shows:
  * your hands and how many fingers are raised on each hand, and which ones
    (tracked only - no dots or lines are drawn on your hands or eyes)
  * where your eyes are looking (LEFT / RIGHT / CENTER)
  * when you blink

Press the  Q  key (with the video window selected), or click the window's X, to quit.

Libraries used:
  * opencv-python  -> opens the camera and draws on the picture
  * mediapipe      -> Google's AI models that find hands and faces
"""

import cv2  # OpenCV: camera + drawing
import mediapipe as mp  # MediaPipe: hand and face detection

# ---------------------------------------------------------------
# 1. SETTINGS - feel free to change these numbers and experiment!
# ---------------------------------------------------------------
CAMERA_INDEX = 0  # 0 = your laptop's built-in camera. Try 1 for a USB camera.
BLINK_THRESHOLD = 0.20  # Eye "openness" below this counts as a blink.
LOOK_LEFT_LIMIT = 0.42  # Iris position below this = looking left.
LOOK_RIGHT_LIMIT = 0.58  # Iris position above this = looking right.
WINDOW_NAME = "Hand, Finger and Eye Tracker"

# Colours in OpenCV are written as (Blue, Green, Red)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)

# Names of the five fingers, in the same order MediaPipe numbers them
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# MediaPipe gives every hand 21 points. These are the numbers of the
# finger TIPS, and of the joint just below each tip.
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_JOINTS = [3, 6, 10, 14, 18]

# Face points (out of 478) we need for the eyes.
# "Right eye" here means the person's right eye.
RIGHT_EYE = {"outer": 33, "inner": 133, "top": 159, "bottom": 145, "iris": 468}
LEFT_EYE = {"outer": 263, "inner": 362, "top": 386, "bottom": 374, "iris": 473}


# ---------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------
def find_raised_fingers(hand_landmarks, hand_label):
    """Return a list like [True, True, False, False, False]
    meaning thumb and index are up, the rest are down."""
    points = hand_landmarks.landmark
    raised = []

    # --- Thumb: it moves sideways, so we compare left/right (x) ---
    thumb_tip_x = points[FINGER_TIPS[0]].x
    thumb_joint_x = points[FINGER_JOINTS[0]].x
    if hand_label == "Right":
        raised.append(thumb_tip_x < thumb_joint_x)
    else:
        raised.append(thumb_tip_x > thumb_joint_x)

    # --- Other 4 fingers: they move up/down, so we compare height (y) ---
    # In images, y = 0 is the TOP, so a smaller y means "higher up".
    for i in range(1, 5):
        tip_y = points[FINGER_TIPS[i]].y
        joint_y = points[FINGER_JOINTS[i]].y
        raised.append(tip_y < joint_y)

    return raised


def distance(point_a, point_b):
    """Straight-line distance between two points."""
    return ((point_a.x - point_b.x) ** 2 + (point_a.y - point_b.y) ** 2) ** 0.5


def eye_openness(face_points, eye):
    """How open the eye is: height divided by width.
    About 0.3 when open, close to 0 when closed."""
    height = distance(face_points[eye["top"]], face_points[eye["bottom"]])
    width = distance(face_points[eye["outer"]], face_points[eye["inner"]])
    return height / width


def iris_position(face_points, eye):
    """Where the iris sits between the two eye corners, left to right:
    0.0 = far left of the eye, 0.5 = middle, 1.0 = far right."""
    corner_a = face_points[eye["outer"]].x
    corner_b = face_points[eye["inner"]].x
    left_corner = min(corner_a, corner_b)
    right_corner = max(corner_a, corner_b)
    iris_x = face_points[eye["iris"]].x
    return (iris_x - left_corner) / (right_corner - left_corner)


def draw_text(image, text, position, color=WHITE):
    """Write text with a black outline so it is easy to read."""
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# ---------------------------------------------------------------
# 3. THE MAIN PROGRAM
# ---------------------------------------------------------------
def main():
    # Open the camera
    # CAP_DSHOW is the camera system Windows cameras work best with
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(CAMERA_INDEX)  # try the default way instead
    if not camera.isOpened():
        print("Could not open the camera. Is another app using it?")
        print("Also check: Windows Settings > Privacy & security > Camera.")
        return

    # Prepare MediaPipe's tools
    mp_hands = mp.solutions.hands
    mp_face_mesh = mp.solutions.face_mesh

    hands_model = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    face_model = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # True = also find the irises (needed for eyes!)
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    blink_count = 0
    eyes_were_closed = False
    failed_reads = 0  # cameras sometimes skip a frame, so we allow a few misses

    print("Camera started. Press Q in the video window to quit.")

    # Keep reading pictures (frames) from the camera, one after another
    while True:
        success, frame = camera.read()
        if not success:
            failed_reads += 1
            if failed_reads > 50:
                print("Could not read from the camera.")
                print("Close other apps that use the camera (Teams, Zoom, Camera app).")
                break
            cv2.waitKey(30)  # wait a moment and try again
            continue
        failed_reads = 0

        # Flip the picture so it behaves like a mirror
        frame = cv2.flip(frame, 1)
        frame_height, frame_width = frame.shape[:2]

        # MediaPipe wants colours as RGB, but OpenCV uses BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Ask the AI models to look at the picture
        hand_results = hands_model.process(rgb_frame)
        face_results = face_model.process(rgb_frame)

        # ---------------- HANDS AND FINGERS ----------------
        total_fingers = 0
        if hand_results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks, hand_results.multi_handedness
            ):
                hand_label = handedness.classification[0].label  # "Left" or "Right"

                # (No dots or lines are drawn on the hand - it is only tracked.)
                raised = find_raised_fingers(hand_landmarks, hand_label)
                count = sum(raised)  # True counts as 1, False as 0
                total_fingers += count

                # Write the info next to the wrist (point number 0)
                wrist = hand_landmarks.landmark[0]
                wx = int(wrist.x * frame_width) - 60
                wy = int(wrist.y * frame_height) + 30
                up_names = [FINGER_NAMES[i] for i, up in enumerate(raised) if up]
                draw_text(frame, f"{hand_label} hand: {count}", (wx, wy), YELLOW)
                draw_text(frame, ", ".join(up_names) or "Fist", (wx, wy + 28))

        draw_text(frame, f"Fingers up: {total_fingers}", (10, 30), GREEN)

        # ---------------- EYES ----------------
        if face_results.multi_face_landmarks:
            face_points = face_results.multi_face_landmarks[0].landmark

            # (No dots are drawn on the eyes - they are only tracked.)
            # Blink detection (average of both eyes)
            openness = (
                eye_openness(face_points, RIGHT_EYE)
                + eye_openness(face_points, LEFT_EYE)
            ) / 2
            eyes_closed = openness < BLINK_THRESHOLD
            if eyes_closed and not eyes_were_closed:
                blink_count += 1  # count once, when the eyes first close
            eyes_were_closed = eyes_closed

            # Gaze direction (average of both irises)
            position = (
                iris_position(face_points, RIGHT_EYE)
                + iris_position(face_points, LEFT_EYE)
            ) / 2
            if eyes_closed:
                gaze = "EYES CLOSED"
            elif position < LOOK_LEFT_LIMIT:
                gaze = "Looking LEFT"
            elif position > LOOK_RIGHT_LIMIT:
                gaze = "Looking RIGHT"
            else:
                gaze = "Looking CENTER"

            draw_text(frame, gaze, (10, 60), YELLOW)
            draw_text(frame, f"Blinks: {blink_count}", (10, 90), YELLOW)
        else:
            draw_text(frame, "No face found", (10, 60), RED)

        draw_text(frame, "Press Q to quit", (10, frame_height - 15))

        # Show the picture in a window
        cv2.imshow(WINDOW_NAME, frame)

        # Wait 1 millisecond for a key press; stop if it is Q
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

        # Stop if the window was closed with its X button
        # (otherwise imshow would just open a new window again)
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    # Clean up when finished
    camera.release()
    hands_model.close()
    face_model.close()
    cv2.destroyAllWindows()


# This line means: only run main() when this file is started directly
if __name__ == "__main__":
    main()
