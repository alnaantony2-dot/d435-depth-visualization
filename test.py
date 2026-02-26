import pyrealsense2 as rs
import numpy as np
import cv2


class RealSenseDepthCamera:
    def __init__(self, width=640, height=480, fps=30):
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Enable streams
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        # Start pipeline
        self.profile = self.pipeline.start(self.config)

        # Get depth scale
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print("Depth scale:", self.depth_scale)

        # Align depth to color
        self.align = rs.align(rs.stream.color)

    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            return None, None, None

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        return depth_frame, depth_image, color_image

    def stop(self):
        self.pipeline.stop()


def main():
    camera = RealSenseDepthCamera()

    try:
        while True:
            depth_frame, depth_image, color_image = camera.get_frames()

            if depth_frame is None:
                continue

            # Colorize depth
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )

            # Center pixel depth
            h, w = depth_image.shape
            cx, cy = w // 2, h // 2
            depth_m = depth_frame.get_distance(cx, cy)

            cv2.circle(color_image, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                color_image,
                f"{depth_m:.2f} m",
                (cx - 40, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            cv2.imshow("RGB", color_image)
            cv2.imshow("Depth", depth_colormap)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
