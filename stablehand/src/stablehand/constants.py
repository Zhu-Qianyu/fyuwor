"""Paper-specified constants (Zeng et al., arXiv:2605.18553)."""

from __future__ import annotations

# State layout: x^h = (p^3, r^6, theta^45) -> dual-hand x in R^{T x 108}
P_DIM = 3
R_DIM = 6
THETA_DIM = 45
HAND_DIM = P_DIM + R_DIM + THETA_DIM  # 54
DUAL_DIM = HAND_DIM * 2  # 108
NUM_HANDS = 2
NUM_QUALITY_CH = 4  # [q_L_W, q_L_F, q_R_W, q_R_F]
NUM_MANO_JOINTS = 16  # wrist + 15 finger joints
NUM_FINGER_JOINTS = 15

# Channel slices inside one hand (54)
SL_P = slice(0, 3)
SL_R = slice(3, 9)
SL_THETA = slice(9, 54)
# Wrist slots that inherit q_W: translation + 6D rotation
SL_WRIST = slice(0, 9)

# Dual-hand slices
SL_LEFT = slice(0, 54)
SL_RIGHT = slice(54, 108)

# Quality / geometry
PALM_RADIUS_MM = 85.0  # r0 in Eq. 1
LN10 = 2.302585092994046  # ln(10) for sigma* = p80(e) / ln(10)
LOW_QUALITY_Q = 0.1  # worst 20% mapped to q < 0.1

# Training (Appendix A)
CLIP_LEN = 150
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 1000
GRAD_CLIP = 1.0
SEED = 42
LAMBDA_W = 1.0
LAMBDA_SMOOTH = 0.1
LAMBDA_WRIST = 5.0
ODE_STEPS = 20
FPS = 30.0

# Architecture (Appendix A)
DIT_DEPTH = 8
DIT_DIM = 512
DIT_HEADS = 8
DIT_FF_MULT = 4
QN_DEPTH = 4
QN_DIM = 256
QN_HEADS = 4
WILOR_FEAT_DIM = 1280
SCENE_DIM = 3072
CAM_POSE_DIM = 9

# Feature dims from frozen estimators
HAND_OBS_COND_DIM = HAND_DIM + WILOR_FEAT_DIM  # 1334

# HaWoR official HOT3D Aria eval sequences (27 videos).
# StableHand reports FULL244 = 244 clips of T=150 from their unpublished
# test list; this 27-video set is the public proxy used by HaWoR.
HAWOR_HOT3D_VAL = [
    "P0001_a68492d5",
    "P0001_9b6feab7",
    "P0014_8254f925",
    "P0011_76ea6d47",
    "P0014_84ea2dcc",
    "P0001_8d136980",
    "P0012_476bae57",
    "P0012_130a66e1",
    "P0014_24cb3bf0",
    "P0010_1c9fe708",
    "P0002_2ea9af5b",
    "P0011_11475e24",
    "P0010_0ecbf39f",
    "P0010_160e551c",
    "P0015_42b8b389",
    "P0012_915e71c6",
    "P0002_65085bfc",
    "P0011_47878e48",
    "P0011_cee8fe4f",
    "P0002_016222d1",
    "P0012_d85e10f6",
    "P0012_119de519",
    "P0010_41c4c626",
    "P0012_f7e3880b",
    "P0009_02511c2f",
    "P0011_72efb935",
    "P0010_924e574e",
]

# Official HOT3D test participants have NO public GT.
HOT3D_TEST_PARTICIPANTS = ["P0004", "P0005", "P0006", "P0008", "P0016", "P0020"]

# ARCTIC official P2 protocol (paper Sec. F)
ARCTIC_P2_TRAIN = ["s01", "s02", "s04", "s06", "s07", "s08", "s09", "s10"]
ARCTIC_P2_VAL = ["s05"]
ARCTIC_P2_TEST = ["s03"]  # GT withheld
