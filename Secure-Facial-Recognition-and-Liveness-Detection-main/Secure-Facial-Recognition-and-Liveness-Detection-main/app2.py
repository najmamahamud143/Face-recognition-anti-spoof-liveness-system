import streamlit as st
import cv2
import numpy as np
import time
import os
import pickle
import random
import mediapipe as mp
from scipy.spatial import distance as dist
from insightface.app import FaceAnalysis

# ==========================================
# DEMO-FAST CONFIGURATION (2-min demo friendly)
# ==========================================
SAVE_DIR = "face_embeddings"
SIMILARITY_THRESHOLD = 0.55  # Standard Login security
MERGE_THRESHOLD = 0.42       # Softer search to find existing users

# Action thresholds (tune for your camera)
MOUTH_AR_THRESH = 0.60
YAW_THRESH = 15
PITCH_THRESH = 10

# Faster action phase
HOLD_SECONDS = 0.22
STEP_TIMEOUT = 0.90

# Faster dot challenge (still usable)
DOT_CHALLENGE_SECONDS = 3.0
DOT_STEP_MIN = 0.55
DOT_STEP_MAX = 0.95
GAZE_DEADZONE = 0.18
DOT_MATCH_RATIO_REQUIRED = 0.58

# Faster light challenge
LIGHT_STEPS = 4
LIGHT_STEP_SECONDS = 0.35
LIGHT_CORR_REQUIRED = 0.50
FACE_ROI_PAD = 0.08  # ROI padding around face bbox for brightness measurement

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# ==========================================
# LIVENESS DETECTOR CLASS (UPGRADED + FAST)
# ==========================================
class LivenessDetector:
    """
    Replay-resistant liveness (demo-fast):
    1) Randomized timed challenge combos (yaw/pitch/mouth) with short holds
    2) Dot + iris gaze-follow challenge (short)
    3) Active light nonce pattern (short) + ROI correlation check
    """
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            refine_landmarks=True  # enables iris landmarks
        )
        self.reset()

    def reset(self):
        self.success = False
        self.instruction_text = "Center your face"
        self.status_color = (255, 255, 255)

        # phase: action -> dot -> light -> done
        self.phase = "action"

        # action timing state
        self.step_started = None
        self.hold_started = None

        # action sequence
        self.action_sequence = self._make_action_sequence()
        self.action_index = 0
        self.current_action = self.action_sequence[self.action_index]
        self.sub_idx = 0

        # dot
        self.dot_started = None
        self.dot_next_switch = None
        self.dot_x = None
        self.dot_y = None
        self.dot_match = 0
        self.dot_total = 0
        self.dot_target_side = "center"

        # light
        self.light_started = None
        self.light_pattern = self._make_light_pattern()
        self.light_idx = -1
        self.light_expected = []
        self.light_measured = []

    # -------------------------
    # Action sequence helpers
    # -------------------------
    def _make_action_sequence(self):
        """
        DEMO-FAST: 2 singles + 1 combo (3 steps total).
        Each entry is either ("look_left",) or ("look_right","open_mouth") etc.
        """
        singles = [("look_left",), ("look_right",), ("open_mouth",), ("nod_up",)]
        combos = [
            ("look_right", "open_mouth"),
            ("look_left", "open_mouth"),
            ("look_right", "nod_up"),
            ("look_left", "nod_up"),
        ]
        random.shuffle(singles)
        seq = singles[:2] + [random.choice(combos)]  # <-- 3 total
        random.shuffle(seq)
        return seq

    def _pretty_action(self, action_tuple):
        if len(action_tuple) == 1:
            return action_tuple[0].replace("_", " ").upper()
        return " THEN ".join([a.replace("_", " ").upper() for a in action_tuple])

    def _start_step_timer(self):
        self.step_started = time.time()
        self.hold_started = None

    # -------------------------
    # Pose / MAR (your original approach)
    # -------------------------
    def get_pose(self, shape, img_h, img_w):
        model_pts = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ])
        img_pts = np.array([
            (shape[1].x * img_w, shape[1].y * img_h),
            (shape[152].x * img_w, shape[152].y * img_h),
            (shape[33].x * img_w, shape[33].y * img_h),
            (shape[263].x * img_w, shape[263].y * img_h),
            (shape[61].x * img_w, shape[61].y * img_h),
            (shape[291].x * img_w, shape[291].y * img_h)
        ], dtype="double")
        camera_matrix = np.array([
            [img_w, 0, img_w / 2],
            [0, img_w, img_h / 2],
            [0, 0, 1]
        ], dtype="double")
        _, rot_vec, _ = cv2.solvePnP(model_pts, img_pts, camera_matrix, np.zeros((4, 1)))
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles = cv2.RQDecomp3x3(rmat)[0]
        return angles[0] * 360, angles[1] * 360  # pitch, yaw

    def get_mar(self, shape, img_h, img_w):
        t = (shape[13].x * img_w, shape[13].y * img_h)
        b = (shape[14].x * img_w, shape[14].y * img_h)
        l = (shape[61].x * img_w, shape[61].y * img_h)
        r = (shape[291].x * img_w, shape[291].y * img_h)
        return dist.euclidean(t, b) / (dist.euclidean(l, r) + 1e-6)

    # -------------------------
    # Iris gaze helpers
    # -------------------------
    def _lm_to_px(self, lm, w, h):
        return np.array([lm.x * w, lm.y * h], dtype=np.float32)

    def _iris_center(self, shape, iris_ids, w, h):
        pts = np.array([self._lm_to_px(shape[i], w, h) for i in iris_ids], dtype=np.float32)
        return pts.mean(axis=0)

    def _gaze_x_for_eye(self, shape, iris_ids, corner_ids, w, h):
        c = self._iris_center(shape, iris_ids, w, h)
        outer = self._lm_to_px(shape[corner_ids[0]], w, h)
        inner = self._lm_to_px(shape[corner_ids[1]], w, h)
        eye_vec = inner - outer
        denom = (np.linalg.norm(eye_vec) + 1e-6)
        t = np.dot(c - outer, eye_vec) / (denom ** 2)  # 0 near outer, 1 near inner
        gaze = (t - 0.5) * 2.0
        return float(np.clip(gaze, -1.0, 1.0))

    def combined_gaze_x(self, shape, w, h):
        left = self._gaze_x_for_eye(shape, [468, 469, 470, 471], (33, 133), w, h)
        right = self._gaze_x_for_eye(shape, [473, 474, 475, 476], (263, 362), w, h)
        return (left + right) / 2.0

    def _side_from_value(self, x):
        if x < -GAZE_DEADZONE:
            return "left"
        if x > GAZE_DEADZONE:
            return "right"
        return "center"

    def _side_from_dot(self, dot_x, w):
        if dot_x < w * 0.4:
            return "left"
        if dot_x > w * 0.6:
            return "right"
        return "center"

    # -------------------------
    # Light nonce helpers
    # -------------------------
    def _make_light_pattern(self):
        return [random.uniform(0.30, 1.0) for _ in range(LIGHT_STEPS)]

    def _corrcoef_safe(self, a, b):
        a = np.array(a, dtype=np.float32)
        b = np.array(b, dtype=np.float32)
        if len(a) < 3 or len(b) < 3:
            return 0.0
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def _measure_face_roi_brightness(self, frame, shape, w, h):
        xs = [int(shape[i].x * w) for i in range(len(shape))]
        ys = [int(shape[i].y * h) for i in range(len(shape))]
        x1, x2 = max(0, min(xs)), min(w - 1, max(xs))
        y1, y2 = max(0, min(ys)), min(h - 1, max(ys))

        pad_x = int((x2 - x1) * FACE_ROI_PAD)
        pad_y = int((y2 - y1) * FACE_ROI_PAD)
        x1 = max(0, x1 - pad_x); x2 = min(w - 1, x2 + pad_x)
        y1 = max(0, y1 - pad_y); y2 = min(h - 1, y2 + pad_y)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def _apply_screen_flash_overlay(self, frame, level):
        level = float(np.clip(level, 0.0, 1.0))
        overlay = np.full_like(frame, int(level * 255))
        return cv2.addWeighted(frame, 0.25, overlay, 0.75, 0)

    # -------------------------
    # Core process
    # -------------------------
    def process(self, frame):
        if self.success:
            return frame, True

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            self.instruction_text = "NO FACE DETECTED"
            self.status_color = (0, 0, 255)
            return frame, False

        shape = res.multi_face_landmarks[0].landmark
        pitch, yaw = self.get_pose(shape, h, w)
        mar = self.get_mar(shape, h, w)

        # ======================================
        # PHASE 1: Action combos (timed + hold)
        # ======================================
        if self.phase == "action":
            if self.step_started is None:
                self._start_step_timer()

            if (time.time() - self.step_started) > STEP_TIMEOUT:
                # timeout -> restart current sub-step
                self._start_step_timer()

            action_tuple = self.current_action
            curr = action_tuple[self.sub_idx]

            met = False
            if curr == "look_left" and yaw > YAW_THRESH:
                met = True
            elif curr == "look_right" and yaw < -YAW_THRESH:
                met = True
            elif curr == "open_mouth" and mar > MOUTH_AR_THRESH:
                met = True
            elif curr == "nod_up" and pitch > PITCH_THRESH:
                met = True

            self.instruction_text = f"ACTION: {self._pretty_action(action_tuple)}"
            self.status_color = (255, 255, 255)

            if met:
                if self.hold_started is None:
                    self.hold_started = time.time()
                if (time.time() - self.hold_started) >= HOLD_SECONDS:
                    # passed current sub-step
                    self.sub_idx += 1
                    self.hold_started = None
                    self.step_started = time.time()

                    if self.sub_idx >= len(action_tuple):
                        # finished tuple
                        self.action_index += 1
                        self.sub_idx = 0
                        self._start_step_timer()

                        if self.action_index >= len(self.action_sequence):
                            self.phase = "dot"
                            self.dot_started = None
                        else:
                            self.current_action = self.action_sequence[self.action_index]
            else:
                self.hold_started = None

            return frame, False

        # ======================================
        # PHASE 2: Dot + gaze follow (fast)
        # ======================================
        if self.phase == "dot":
            if self.dot_started is None:
                self.dot_started = time.time()
                self.dot_next_switch = time.time() + 0.6  # small pause at start
                self.dot_x = int(w * 0.5)
                self.dot_y = int(h * 0.25)
                self.dot_match = 0
                self.dot_total = 0

            elapsed = time.time() - self.dot_started
            if elapsed > DOT_CHALLENGE_SECONDS:
                ratio = (self.dot_match / max(1, self.dot_total))
                if ratio >= DOT_MATCH_RATIO_REQUIRED:
                    self.phase = "light"
                    self.light_started = None
                else:
                    # fail -> restart dot
                    self.dot_started = None
                return frame, False

            if time.time() >= self.dot_next_switch:
                target = random.choice(["left", "right"])
                if target == "left":
                    self.dot_x = int(w * random.uniform(0.14, 0.30))
                else:
                    self.dot_x = int(w * random.uniform(0.70, 0.86))
                self.dot_y = int(h * random.uniform(0.18, 0.35))
                self.dot_next_switch = time.time() + random.uniform(DOT_STEP_MIN, DOT_STEP_MAX)

            self.dot_target_side = self._side_from_dot(self.dot_x, w)

            gaze_x = self.combined_gaze_x(shape, w, h)
            gaze_side = self._side_from_value(gaze_x)

            self.dot_total += 1
            if gaze_side == self.dot_target_side:
                self.dot_match += 1

            self.instruction_text = "FOLLOW THE DOT WITH YOUR EYES"
            self.status_color = (0, 255, 255)

            cv2.circle(frame, (self.dot_x, self.dot_y), 14, (0, 255, 255), -1)
            cv2.putText(frame, f"Target: {self.dot_target_side.upper()}  Gaze: {gaze_side.upper()}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

            return frame, False

        # ======================================
        # PHASE 3: Active light nonce pattern (fast)
        # ======================================
        if self.phase == "light":
            if self.light_started is None:
                self.light_started = time.time()
                self.light_idx = -1
                self.light_expected = []
                self.light_measured = []

            step_elapsed = time.time() - self.light_started
            idx = int(step_elapsed / LIGHT_STEP_SECONDS)

            if idx >= LIGHT_STEPS:
                corr = self._corrcoef_safe(self.light_expected, self.light_measured)
                if corr >= LIGHT_CORR_REQUIRED:
                    self.phase = "done"
                    self.success = True
                    self.instruction_text = "VERIFIED!"
                    self.status_color = (0, 255, 0)
                    return frame, True
                else:
                    # restart light
                    self.light_started = None
                    return frame, False

            level = self.light_pattern[idx]
            flashed = self._apply_screen_flash_overlay(frame, level)

            meas = self._measure_face_roi_brightness(frame, shape, w, h)
            if idx != self.light_idx:
                self.light_idx = idx
                self.light_expected.append(level)
                self.light_measured.append(meas)

            self.instruction_text = "LIGHT CHECK: KEEP STILL"
            self.status_color = (255, 255, 0)

            cv2.putText(flashed, f"Flash {idx+1}/{LIGHT_STEPS}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

            return flashed, False

        # fallback
        self.success = True
        return frame, True

# ==========================================
# IDENTITY SYSTEM
# ==========================================
class IdentitySystem:
    def __init__(self):
        self.liveness = LivenessDetector()
        self.app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'],
                                allowed_modules=['detection', 'recognition'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.known_faces = {}
        self.load_embeddings()

    def load_embeddings(self):
        self.known_faces = {}
        for f in os.listdir(SAVE_DIR):
            if f.endswith('.pkl'):
                name = os.path.splitext(f)[0].replace("_", " ")
                with open(os.path.join(SAVE_DIR, f), "rb") as file:
                    data = pickle.load(file)
                    self.known_faces[name] = data if isinstance(data, list) else [data]

    def recognize(self, frame, threshold=SIMILARITY_THRESHOLD):
        faces = self.app.get(cv2.resize(frame, (0, 0), fx=0.5, fy=0.5))
        if not faces:
            return None, 0.0
        face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))
        best_match, best_score = None, 0.0
        for name, emb_list in self.known_faces.items():
            for ref_emb in emb_list:
                sim = np.dot(face.embedding, ref_emb) / (np.linalg.norm(face.embedding) * np.linalg.norm(ref_emb))
                if sim > best_score:
                    best_score = sim
                    best_match = name
        return (best_match, best_score) if best_score >= threshold else (None, best_score)

    def save_user(self, name, embs, update=False):
        avg_emb = np.mean(embs, axis=0)
        if update and name in self.known_faces:
            self.known_faces[name].append(avg_emb)
        else:
            self.known_faces[name] = [avg_emb]
        file_path = os.path.join(SAVE_DIR, f"{name.replace(' ','_')}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(self.known_faces[name], f)

    def draw_ui(self, frame, text, color, verified=False, user_name=""):
        h, w, _ = frame.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w//2, h//2), int(min(h, w) * 0.35), 255, -1)
        bg = cv2.addWeighted(frame, 0.2, np.zeros_like(frame), 0.8, 0)
        final = cv2.bitwise_and(bg, bg, mask=cv2.bitwise_not(mask))
        final = cv2.add(final, cv2.bitwise_and(frame, frame, mask=mask))
        cv2.circle(final, (w//2, h//2), int(min(h, w)*0.35), color, 4)
        msg = f"HELLO, {user_name.upper()}" if verified else text
        cv2.putText(final, msg, (w//2-260, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return final

# ==========================================
# STREAMLIT UI
# ==========================================
def main():
    st.set_page_config(page_title="SecureGate AI", layout="centered")

    if 'system' not in st.session_state:
        st.session_state.system = IdentitySystem()
        st.session_state.page = "landing"

    # --- LANDING PAGE ---
    if st.session_state.page == "landing":
        st.title("🛡️ SecureGate AI")
        if st.button("Login", use_container_width=True, key="land_login"):
            st.session_state.system.liveness = LivenessDetector()
            st.session_state.page = "login"
            st.rerun()
        if st.button("Register New User", use_container_width=True, key="land_reg"):
            st.session_state.reg_step = -1
            st.session_state.temp_embs = []
            st.session_state.page = "register"
            st.rerun()

    # --- REGISTRATION PAGE ---
    elif st.session_state.page == "register":
        st.title("📝 Enrollment & Identity Repair")

        if st.session_state.reg_step == -1:
            st.subheader("Step 1: Identity Verification")
            img = st.camera_input("Face Scan", key="reg_gate_scan")
            if img:
                f_bytes = np.asarray(bytearray(img.read()), dtype=np.uint8)
                frame = cv2.imdecode(f_bytes, 1)
                match, _ = st.session_state.system.recognize(frame, threshold=MERGE_THRESHOLD)

                if match:
                    st.warning(f"Face recognized as **{match}**.")
                    st.info("You already have an account. Use the button below to add your current look to your profile.")
                    col1, col2 = st.columns(2)
                    if col1.button(f"Update {match}'s Look", key="update_look_btn"):
                        st.session_state.target_name = match
                        st.session_state.reg_step = 0
                        st.rerun()
                    if col2.button("Go to Login", key="nav_to_login"):
                        st.session_state.page = "login"
                        st.rerun()
                else:
                    st.success("No existing record found. Proceed to register.")
                    if st.button("Begin Enrollment", key="start_enroll_btn"):
                        st.session_state.target_name = None
                        st.session_state.reg_step = 0
                        st.rerun()

        elif st.session_state.reg_step < 5:
            POSES = ["Straight", "Right", "Left", "Smile", "Up"]
            st.subheader(f"Pose {st.session_state.reg_step+1}: {POSES[st.session_state.reg_step]}")
            img = st.camera_input(f"Capture {st.session_state.reg_step}", key=f"pose_capture_{st.session_state.reg_step}")
            if img:
                f_bytes = np.asarray(bytearray(img.read()), dtype=np.uint8)
                frame = cv2.imdecode(f_bytes, 1)
                faces = st.session_state.system.app.get(frame)
                if faces:
                    st.session_state.temp_embs.append(faces[0].embedding)
                    st.session_state.reg_step += 1
                    st.rerun()
                else:
                    st.error("No face detected. Please retake.")

        else:
            if st.session_state.get('target_name'):
                if st.button(f"Finalize Update for {st.session_state.target_name}", key="confirm_upd"):
                    st.session_state.system.save_user(st.session_state.target_name, st.session_state.temp_embs, update=True)
                    st.success("Appearance updated!")
                    time.sleep(1)
                    st.session_state.page = "landing"
                    st.rerun()
            else:
                name = st.text_input("Enter Full Name:", key="new_name_input")
                if name and st.button("Create Profile", key="confirm_save"):
                    st.session_state.system.save_user(name, st.session_state.temp_embs)
                    st.success("Registered successfully!")
                    time.sleep(1)
                    st.session_state.page = "landing"
                    st.rerun()

    # --- LOGIN PAGE ---
    elif st.session_state.page == "login":
        st.title("🔒 Secure Login")

        col_back, col_tools = st.columns([1, 2])
        with col_back:
            if st.button("Cancel", key="abort_login"):
                st.session_state.page = "landing"
                st.rerun()

        with col_tools:
            if st.button("Restart Liveness", key="restart_live"):
                st.session_state.system.liveness.reset()
                st.rerun()

        frame_placeholder = st.empty()
        status_box = st.empty()

        cap = cv2.VideoCapture(0)
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            frame, is_live = st.session_state.system.liveness.process(frame)

            if is_live:
                name, _ = st.session_state.system.recognize(frame)
                if name:
                    display = st.session_state.system.draw_ui(frame, "Access Granted", (0, 255, 0), True, name)
                    frame_placeholder.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
                    cap.release()
                    time.sleep(2)
                    st.session_state.page = "landing"
                    st.rerun()
                else:
                    display = st.session_state.system.draw_ui(frame, "SCANNING...", (255, 255, 255))
                    if time.time() - start_time > 5:
                        with status_box:
                            st.error("Not recognized?")
                            if st.button("Register/Update Profile", key="login_timeout_redirect"):
                                cap.release()
                                st.session_state.reg_step = -1
                                st.session_state.page = "register"
                                st.rerun()
            else:
                display = st.session_state.system.draw_ui(
                    frame,
                    st.session_state.system.liveness.instruction_text,
                    st.session_state.system.liveness.status_color
                )

            frame_placeholder.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))

        cap.release()

if __name__ == "__main__":
    main()
