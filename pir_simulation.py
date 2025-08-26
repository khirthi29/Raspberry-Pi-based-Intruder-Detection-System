import random
import time

class SyntheticPIR:
    def __init__(self, motion_prob=0.02, min_duration=1, max_duration=3, fps=30):
        """
        motion_prob: Probability of motion in any given frame
        min_duration, max_duration: Duration (in seconds) the PIR stays active after a motion
        fps: Frames per second of the video simulation
        """
        self.motion_prob = motion_prob
        self.min_frames = int(min_duration * fps)
        self.max_frames = int(max_duration * fps)
        self.fps = fps
        self.motion_active = False
        self.remaining_motion_frames = 0

    def update(self):
        """
        Call this method every frame to get PIR status (True for motion detected, else False)
        """
        if self.motion_active:
            self.remaining_motion_frames -= 1
            if self.remaining_motion_frames <= 0:
                self.motion_active = False
            return True

        # Random chance to simulate new motion
        if random.random() < self.motion_prob:
            self.motion_active = True
            self.remaining_motion_frames = random.randint(self.min_frames, self.max_frames)
            return True

        return False

