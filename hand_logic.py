from collections import deque, Counter

# ---------- Settings ----------
CONF_TH = 0.5        # keypoint confidence threshold
SMOOTH_FRAMES = 5    # kitne frames ka majority vote lena hai

# Keypoint indices (YOLOv8-Pose / COCO)
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10

# Har person (ID) ki last frames ki history
_histories = {}


def hand_state(kp, conf):
    """Wrist shoulder se upar (y chhota) ho to hand raised.
    Returns: 'LEFT', 'RIGHT', 'BOTH' ya 'NONE'."""
    left = (conf[L_WRIST] > CONF_TH and conf[L_SHOULDER] > CONF_TH
            and kp[L_WRIST][1] < kp[L_SHOULDER][1])
    right = (conf[R_WRIST] > CONF_TH and conf[R_SHOULDER] > CONF_TH
             and kp[R_WRIST][1] < kp[R_SHOULDER][1])
    if left and right:
        return "BOTH"
    if left:
        return "LEFT"
    if right:
        return "RIGHT"
    return "NONE"


def smooth(pid, state):
    """Last SMOOTH_FRAMES frames ka majority vote (flicker hatane ke liye)."""
    h = _histories.setdefault(pid, deque(maxlen=SMOOTH_FRAMES))
    h.append(state)
    return Counter(h).most_common(1)[0][0]