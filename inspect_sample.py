import numpy as np
import cv2

# Load sample
sample = np.load("data/raw/HELLO/sample_050.npy")

print("Sample Shape:", sample.shape)

# Hand Connections
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

# Scale velocity arrows
VELOCITY_SCALE = 300

DRAW_SCALE = 180

CENTER_X = 250
CENTER_Y = 500

# Store Index Finger Trajectory
trajectory = []

# Play Animation
while True:
    trajectory.clear()
    for frame_idx, frame_data in enumerate(sample):

        canvas = np.ones((600, 600, 3), dtype=np.uint8) * 255

        # Split features
        position = frame_data[:63].reshape(21, 3)
        velocity = frame_data[63:].reshape(21, 3)

        # Save Index Fingertip

        tip_x = int(CENTER_X + position[8, 0] * DRAW_SCALE)
        tip_y = int(CENTER_Y + position[8, 1] * DRAW_SCALE)

        trajectory.append((tip_x, tip_y))

        # Draw Skeleton
        for start, end in connections:
            x1 = int(CENTER_X + position[start, 0] * DRAW_SCALE)
            y1 = int(CENTER_Y + position[start, 1] * DRAW_SCALE)

            x2 = int(CENTER_X + position[end, 0] * DRAW_SCALE)
            y2 = int(CENTER_Y + position[end, 1] * DRAW_SCALE)

            cv2.line(canvas, (x1, y1), (x2, y2), (0,0,255), 2)

        # Draw Landmarks
        for i in range(21):
            x = int(CENTER_X + position[i, 0] * DRAW_SCALE)
            y = int(CENTER_Y + position[i, 1] * DRAW_SCALE)

            cv2.circle(canvas, (x, y), 6, (0,255,0), -1)

            cv2.putText(
                canvas,
                str(i),
                (x+5, y-5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255,0,0),
                1
            )

        # Draw Fingertip Trajectory
        for i in range(1, len(trajectory)):
            cv2.line(
                canvas,
                trajectory[i - 1],
                trajectory[i],
                (255, 150, 0),  # Orange
                3
            )

        # Draw Velocity Arrows
        for i in range(21):

            x = int(position[i,0] * 500 + 50)
            y = int(position[i,1] * 500 + 50)

            vx = velocity[i,0]
            vy = velocity[i,1]

            end_x = int(x + vx * VELOCITY_SCALE)
            end_y = int(y + vy * VELOCITY_SCALE)

            cv2.arrowedLine(
                canvas,
                (x, y),
                (end_x, end_y),
                (255, 0, 255),   # Purple arrow
                2,
                tipLength=0.3
            )

        # Display Information
        cv2.putText(
            canvas,
            f"Frame: {frame_idx+1}/{len(sample)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,0,0),
            2
        )

        cv2.imshow("Hand Position + Velocity", canvas)

        key = cv2.waitKey(100)

        if key == ord('q'):
            cv2.destroyAllWindows()
            exit()