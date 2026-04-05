 --- FIX 3: Temporal Smoothing Variables ---
# We will track how many frames in a row a person is cheating
consecutive_cheating_frames = 0
FRAMES_TO_TRIGGER = 15  # At 30fps, they must hold the pose for 0.5 seconds