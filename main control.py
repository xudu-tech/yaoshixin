import os
import subprocess
import cv2
import time
import threading
import numpy as np
import smbus2
import atexit
import signal
import sys
import sqlite3
import re
import serial
from rapidocr_onnxruntime import RapidOCR
from collections import deque, Counter, defaultdict
from datetime import datetime, timedelta
from flask import Flask, Response, jsonify, render_template_string, request

# 引入瑞芯微 NPU 运行库
from rknnlite.api import RKNNLite
from rknn_postprocess import yolov8_post_process
from PIL import Image, ImageDraw, ImageFont

import sherpa_onnx
import sounddevice as sd

# ==========================================
# 【语音识别底层引擎 (Sherpa-ONNX SenseVoice)】
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASR_MODEL_DIR = os.path.join(BASE_DIR, "voice_ai_offline", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17")

try:
    asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=os.path.join(ASR_MODEL_DIR, "model.int8.onnx"),
        tokens=os.path.join(ASR_MODEL_DIR, "tokens.txt"),
        num_threads=1,
        use_itn=True
    )
    print("✅ SenseVoice 语音识别大模型加载完成")
except Exception as e:
    print(f"❌ ASR 模型加载失败: {e}")
    asr = None

# 全局防回音锁：Piper 说话时设为 True，麦克风会主动变成“聋子”
is_speaking = False

app = Flask(__name__)

# ==========================================
# 【系统日志队列】(保留最新30条，防止内存泄漏)
# ==========================================
sys_logs = deque(maxlen=30)


def add_log(level, msg):
    """
    level: "INFO", "SUCCESS", "WARN", "ERROR"
    """
    timestamp = datetime.now().strftime("%H:%M:%S")
    sys_logs.append({"time": timestamp, "level": level, "msg": msg})
    print(f"[{timestamp}] [{level}] {msg}")


# ==========================================
# 【视觉文字读取引擎 (RapidOCR - ONNX 离线完全体)】
# ==========================================
OCR_MODEL_DIR = os.path.join(BASE_DIR, "voice_ai_offline", "ocr_models")
try:
    # 💡 文件名已经完全适配你最新截图里的名字！
    ocr_engine = RapidOCR(
        det_model_path=os.path.join(OCR_MODEL_DIR, "ch_PP-OCRv4_det_mobile.onnx"),
        cls_model_path=os.path.join(OCR_MODEL_DIR, "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        rec_model_path=os.path.join(OCR_MODEL_DIR, "ch_PP-OCRv4_rec_mobile.onnx")
    )
    add_log("SUCCESS", "✅ 离线 ONNX-OCR 视觉引擎已成功挂载！")
except Exception as e:
    add_log("ERROR", f"❌ OCR 引擎加载失败: {e}")
    ocr_engine = None


def parse_expiration_date(frame, box):
    """提取日期，带有边界保护和简单的正则匹配"""
    if ocr_engine is None: return None
    try:
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        # 稍微放大裁剪区域，防止日期边缘被切
        pad_x, pad_y = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop_img = frame[y1:y2, x1:x2]
        if crop_img.size == 0: return None

        result, _ = ocr_engine(crop_img)
        if result:
            for line in result:
                text = line[2]
                # 兼容 202x-xx-xx, 202x.xx.xx, 202x年xx月, 或者干脆 202612 连在一块的
                match = re.search(r'(202\d[-./_年]\d{1,2}[-./_月]\d{1,2})|(202\d{4})|(202\d[-./_]\d{1,2})', text)
                if match:
                    # 简单清洗一下格式，变成更标准的字符串
                    raw_date = match.group(0).replace('年', '-').replace('月', '-').replace('.', '-')
                    if raw_date.endswith('-'): raw_date = raw_date[:-1]
                    return raw_date
    except Exception as e:
        pass
    return None


# ==========================================
# 【语音交互状态机全局变量】
# ==========================================
interaction_state = {
    "awaiting_alarm_confirm": False,  # 是否正在等待长者确认吃药
    "alarm_pill_code": None,
    "alarm_amount": 0
}


def _speak_thread_task(text):
    global is_speaking
    is_speaking = True  # 🔒 锁住麦克风
    try:
        piper_dir = "/root/my_yolo_servo_project/voice_ai_offline"
        # 必须用 os.system 阻塞执行，等播完再往下走
        cmd = f'cd {piper_dir} && echo "{text}" | LD_LIBRARY_PATH=. ./piper --model zh_CN-huayan-medium.onnx --output_file /tmp/tts.wav && aplay /tmp/tts.wav'
        os.system(cmd)
    except Exception as e:
        add_log("ERROR", f"Piper 播放失败: {e}")
    finally:
        time.sleep(0.5)  # 留 0.5 秒的硬件回音消除时间
        is_speaking = False  # 🔓 解锁麦克风


def tts_speak(text):
    """
    统一的 Piper 离线语音播报出口 (带多线程防回音锁)
    """
    add_log("INFO", f"🗣️ 系统语音: {text}")
    # 💡 新增：把机器人的回复存入聊天记录
    with state["lock"]:
        state["chat_history"].append({"role": "bot", "text": text, "time": datetime.now().strftime("%H:%M:%S")})

    # 丢入独立后台线程，防止把视频流和摄像头卡死
    threading.Thread(target=_speak_thread_task, args=(text,)).start()


# ==========================================
# 【4G 模块拨号控制 (备战国赛新增)】
# ==========================================
def _at_call_thread_task(phone_number):
    """底层4G模块拨号异步线程任务"""
    global state
    with state["lock"]:
        if state["is_calling"]: return  # 如果正在打，直接拦截
        state["is_calling"] = True

    add_log("WARN", f"☎️ 4G模块正在通过串口发送 AT 指令，呼叫紧急联系人: {phone_number}")
    try:
        ser = serial.Serial('/dev/ttyUSB2', 115200, timeout=1)
        ser.write(f"ATD{phone_number};\r\n".encode())

        # 保持呼叫状态 25 秒，让手机响铃
        for _ in range(25):
            if not state["is_running"]: break
            time.sleep(1)

        # 挂断
        ser.write(b"ATH\r\n")
        ser.close()
        add_log("SUCCESS", "☎️ 紧急电话呼叫挂断，4G模块释放通道")
    except Exception as e:
        add_log("ERROR", f"❌ 4G模块拨号失败，请检查串口或天线: {e}")
    finally:
        with state["lock"]:
            state["is_calling"] = False


def trigger_emergency_call():
    """统一电话报警入口"""
    target_phone = state.get("emergency_phone", "")
    if len(target_phone) == 11:
        threading.Thread(target=_at_call_thread_task, args=(target_phone,)).start()
    else:
        add_log("ERROR", "❌ 未检测到合法的11位紧急联系人电话，放弃呼叫")


# ==========================================
# 【比赛最终配置 - 双擎架构】
# ==========================================
RKNN_MODEL = "yolov8n.rknn"
FEATURE_EXTRACTOR_MODEL = "feature_extractor.rknn"
CLASSES = ("pill_a", "pill_b", "pill_c", "pill_d", "pill_e", "pill_f")

IMG_SIZE = 416
CONF_THRESH = 0.60
VIDEO_SOURCE = "/dev/video21"
PORT = 8080
LOCK_FRAMES = 10
TIME_HOLD = 1.0

TARGET_LUX_MIN = 85
TARGET_LUX_MAX = 125
LED_PWM_CHANNEL = 4

PILL_INFO = {
    "pill_a": {"name": "金感胶囊", "desc": "用于缓解轻微疼痛、发热及鼻塞等感冒症状。", "warn": "饭后服用，不可空腹。"},
    "pill_b": {"name": "猴耳环消炎胶囊", "desc": "清热解毒，凉血消肿。适用于急性咽喉炎、胃肠炎等。",
               "warn": "过敏者禁用，用药期间避免饮酒。"},
    "pill_c": {"name": "复方金银花颗粒", "desc": "清热解毒，凉血。用于风热感冒，咽炎等。", "warn": "每日一次，温水送服。"},
    "pill_d": {"name": "小柴胡颗粒", "desc": "解表散热，疏肝和胃. 用于外感病，邪犯少阳证。",
               "warn": "开水冲服，风寒感冒者不适用。"},
    "pill_e": {"name": "风油精", "desc": "清凉，止痛，驱风，止痒。用于蚊虫叮咬及伤风引起的头痛。",
               "warn": "外用药，孕妇及婴幼儿慎用。"},
    "pill_f": {"name": "布洛芬缓释胶囊", "desc": "缓解轻至中度疼痛如头痛、关节痛，及感冒引起的发热。",
               "warn": "整粒吞服，活动性消化性溃疡者禁用。"},
    "none": {"name": "未识别", "desc": "请放置药物于镜头前", "warn": "保持光线充足"}
}

CLASS_COLORS = {
    "pill_a": (255, 105, 180), "pill_b": (255, 165, 0), "pill_c": (0, 229, 255),
    "pill_d": (255, 215, 0), "pill_e": (50, 205, 50), "pill_f": (147, 112, 219), "none": (0, 255, 127)
}

# ==========================================
# 【定时闹铃与喇叭播报线程】(带语音交互闭环版)
# ==========================================
triggered_alarms = set()  # 记录今天已经响过的闹铃，防止一分钟内重复触发


def alarm_worker():
    global interaction_state, state
    while state["is_running"]:
        now = datetime.now()
        current_time_str = now.strftime("%H:%M")
        current_date_str = now.strftime("%Y-%m-%d")

        try:
            # 💡 逻辑 A：如果当前正处于“等待吃药确认”状态
            if interaction_state["awaiting_alarm_confirm"]:
                state["alarm_timeout_counter"] += 1
                if state["alarm_timeout_counter"] >= 6:
                    add_log("ERROR", "🚨 警告：吃药闹铃超时未响应！长者可能发生意外！")
                    tts_speak("警告。由于您长时间未确认服药，系统正在为您给紧急联系人拨打电话。")
                    trigger_emergency_call()
                    interaction_state["awaiting_alarm_confirm"] = False
                    state["alarm_timeout_counter"] = 0

            # 💡 逻辑 B：正常的闹钟时间检索
            conn = sqlite3.connect(SQLITE_DB_PATH)
            c = conn.cursor()
            c.execute("SELECT id, time, code, amount FROM alarms WHERE is_active = 1")
            alarms = c.fetchall()

            for aid, atime, acode, aamount in alarms:
                trigger_key = f"{current_date_str}_{aid}"

                # 时间匹配且今天还没响过
                if atime == current_time_str and trigger_key not in triggered_alarms:
                    pill_name = PILL_INFO.get(acode, {}).get("name", acode)

                    speak_text = f"爷爷奶奶，时间到了。该吃 {pill_name} 了，每次 {aamount} 粒。如果您听到了，请对我说：吃过了。"
                    tts_speak(speak_text)
                    threading.Thread(target=beep).start()

                    interaction_state["awaiting_alarm_confirm"] = True
                    interaction_state["alarm_pill_code"] = acode
                    interaction_state["alarm_amount"] = aamount
                    state["alarm_timeout_counter"] = 0

                    add_log("WARN", f"⏰ 闹铃触发：等待长者语音确认服用 {pill_name}")
                    triggered_alarms.add(trigger_key)

            conn.close()
        except Exception as e:
            add_log("ERROR", f"闹铃检测异常: {e}")

        time.sleep(10)  # 每10秒检查一次时间


# 💡 动态注册的自定义药品特征库
USER_CUSTOM_PILLS_DB = {}
BANNED_FEATURES_DB = []

TF_CARD_DIR = "/run/media/mmcblk1p1"

if os.path.exists(TF_CARD_DIR):
    DB_PATH = os.path.join(TF_CARD_DIR, "custom_pills_db.npz")
    SQLITE_DB_PATH = os.path.join(TF_CARD_DIR, "medication_info.db")
else:
    DB_PATH = "custom_pills_db.npz"
    SQLITE_DB_PATH = "medication_info.db"


def init_sqlite_db():
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    # 现有的药品表
    c.execute('''CREATE TABLE IF NOT EXISTS pills
                 (code TEXT PRIMARY KEY,
                  name TEXT,
                  exp_date TEXT,
                  usage TEXT,
                  precautions TEXT,
                  inventory INTEGER)''')
    # 💡 新增：用药闹铃表
    c.execute('''CREATE TABLE IF NOT EXISTS alarms
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  time TEXT,          -- 闹钟时间，例如 "08:30"
                  code TEXT,          -- 药品代码
                  amount INTEGER,     -- 每次服用数量
                  is_active INTEGER DEFAULT 1)''')

    # 💡 新增：进出库日志表
    c.execute('''CREATE TABLE IF NOT EXISTS inventory_logs
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  code TEXT,
                  action TEXT,
                  amount INTEGER,
                  timestamp DATETIME DEFAULT (datetime('now', 'localtime')))''')

    # 💡 新增：系统全局配置表（用来存手机号）
    c.execute('''CREATE TABLE IF NOT EXISTS system_config
                 (key TEXT PRIMARY KEY, value TEXT)''')
    c.execute("INSERT OR IGNORE INTO system_config (key, value) VALUES ('emergency_phone', '13800138000')")

    c.execute("SELECT count(*) FROM pills")
    if c.fetchone()[0] == 0:
        default_data = [
            ("pill_a", "金感胶囊", "2028-12-31", "口服，一次2粒，一日2-3次", "饭后服用，不可空腹。", 20),
            ("pill_b", "猴耳环消炎胶囊", "2027-10-15", "口服，一次3粒，一日3次", "过敏者禁用，用药期间避免饮酒。", 15),
            ("pill_c", "复方金银花颗粒", "2028-05-20", "开水冲服，一次1袋，一日2-3次", "每日一次，温水送服。", 30),
            ("pill_d", "小柴胡颗粒", "2029-01-10", "开水冲服，一次1-2袋，一日3次", "风寒感冒者不适用。", 8),
            ("pill_e", "风油精", "2027-08-08", "外用，涂擦于患处", "外用药，孕妇及婴幼儿慎用。", 5),
            ("pill_f", "布洛芬缓释胶囊", "2028-11-30", "口服，一次1粒，一日2次(早晚各1次)",
             "整粒吞服，活动性消化性溃疡者禁用。", 12)
        ]
        c.executemany("INSERT INTO pills (code, name, exp_date, usage, precautions, inventory) VALUES (?,?,?,?,?,?)",
                      default_data)

        # 为初始数据模拟几条入库记录
        for row in default_data:
            c.execute("INSERT INTO inventory_logs (code, action, amount) VALUES (?, ?, ?)", (row[0], "in", row[5]))

    # 💡 读取紧急联系电话
    c.execute("SELECT value FROM system_config WHERE key='emergency_phone'")
    row = c.fetchone()
    if row:
        state["emergency_phone"] = row[0]

    conn.commit()
    conn.close()
    add_log("SUCCESS", "🗄️ 本地 SQLite 药品知识库及流水日志初始化完成")


def load_custom_db():
    global USER_CUSTOM_PILLS_DB, BANNED_FEATURES_DB
    if os.path.exists(DB_PATH):
        try:
            data = np.load(DB_PATH, allow_pickle=True)
            USER_CUSTOM_PILLS_DB = {}
            BANNED_FEATURES_DB = []
            for k in data.files:
                feats = data[k]
                feat_list = [feats.tolist()] if feats.ndim == 1 else list(feats)

                if k == "__BANNED__":
                    BANNED_FEATURES_DB = feat_list
                else:
                    USER_CUSTOM_PILLS_DB[k] = feat_list
        except Exception as e:
            print(f"读取特征库异常: {e}")


font_engine = None
try:
    font_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    ]
    for path in font_paths:
        try:
            font_engine = ImageFont.truetype(path, 22)
            add_log("SUCCESS", f"✅ 视觉标签引擎：成功绑定中文字体库 -> {path.split('/')[-1]}")
            break
        except:
            continue
    if font_engine is None: font_engine = ImageFont.load_default()
except:
    pass


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / float(box1_area + box2_area - inter_area)


# ==========================================
# 【硬件控制与底层组件】
# ==========================================
class SimplePCA9685:
    def __init__(self, bus_num=1, address=0x40):
        self.bus = smbus2.SMBus(bus_num)
        self.address = address
        self.write_byte(0x00, 0x00)
        self.set_pwm_freq(50)

    def write_byte(self, reg, value): self.bus.write_byte_data(self.address, reg, value)

    def set_pwm_freq(self, freq_hz):
        prescale_val = int((25000000.0 / 4096.0 / freq_hz) - 1.0)
        old_mode = self.bus.read_byte_data(self.address, 0x00)
        new_mode = (old_mode & 0x7F) | 0x10
        self.write_byte(0x00, new_mode)
        self.write_byte(0xFE, prescale_val)
        self.write_byte(0x00, old_mode)
        time.sleep(0.005)
        self.write_byte(0x00, old_mode | 0x80)

    def set_pwm(self, channel, on, off):
        reg = 0x06 + 4 * channel
        self.write_byte(reg, on & 0xFF);
        self.write_byte(reg + 1, on >> 8)
        self.write_byte(reg + 2, off & 0xFF);
        self.write_byte(reg + 3, off >> 8)

    def set_servo_angle(self, channel, angle):
        angle = max(0, min(180, angle))
        pulse = int(102 + (angle / 180.0) * (512 - 102))
        self.set_pwm(channel, 0, pulse)


try:
    servo_board = SimplePCA9685(bus_num=4)
    add_log("SUCCESS", "✅ 硬件外设：PCA9685 驱动板已成功握手。")
except:
    servo_board = None
    add_log("ERROR", "❌ PCA9685 驱动板挂载失败, 硬件控制离线")


def set_led_brightness(channel=LED_PWM_CHANNEL, percent=0):
    if servo_board is None: return
    percent = max(0, min(100, percent))
    if percent == 0:
        servo_board.set_pwm(channel, 0, 4096)
    elif percent == 100:
        servo_board.set_pwm(channel, 4096, 0)
    else:
        pulse = int((percent / 100.0) * 4095)
        servo_board.set_pwm(channel, 0, pulse)


BUZZER_GPIO = 115
BUZZER_COOLDOWN = 2.0
last_beep_time = 0


def init_buzzer():
    try:
        if not os.path.exists(f"/sys/class/gpio/gpio{BUZZER_GPIO}"):
            with open("/sys/class/gpio/export", "w") as f:
                f.write(str(BUZZER_GPIO))
            time.sleep(0.1)

        with open(f"/sys/class/gpio/gpio{BUZZER_GPIO}/direction", "w") as f:
            f.write("out")

        with open(f"/sys/class/gpio/gpio{BUZZER_GPIO}/value", "w") as f:
            f.write("0")
        return True
    except Exception as e:
        add_log("WARN", f"⚠ 蜂鸣器 GPIO 初始化失败: {e}")
        return False


def beep():
    global last_beep_time
    try:
        now = time.time()
        if now - last_beep_time < BUZZER_COOLDOWN:
            return
        last_beep_time = now

        with open(f"/sys/class/gpio/gpio{BUZZER_GPIO}/value", "w") as f:
            f.write("1")
        time.sleep(0.2)
        with open(f"/sys/class/gpio/gpio{BUZZER_GPIO}/value", "w") as f:
            f.write("0")
    except Exception:
        pass


init_buzzer()


def smooth_reset_servo():
    if servo_board is None: return
    start_x = state["current_angle_x"]
    start_y = state["current_angle_y"]
    steps = 40
    for i in range(1, steps + 1):
        curr_x = start_x + (90.0 - start_x) * (i / steps)
        curr_y = start_y + (0.0 - start_y) * (i / steps)
        try:
            servo_board.set_servo_angle(channel=0, angle=int(curr_x))  # 左右回正
            servo_board.set_servo_angle(channel=1, angle=int(curr_y))  # 上下回正
        except:
            pass
        time.sleep(0.015)
    state["current_angle_x"] = 90.0
    state["current_angle_y"] = 5


state = {
    "is_running": True, "latest_frame": None, "current_pill": "none", "current_conf": 0.0,
    "infer_ms": 0.0, "fps": 0.0, "last_detect_time": 0, "last_request_time": 0, "alert": "",
    "servo_active": False, "target_pill": "none", "target_detect_count": 0, "active_pills": {},
    "current_angle_x": 90.0, "current_angle_y": 90.0,
    "sweep_direction_x": 1.0, "y_direction": 1.0,
    "last_sweep_time": 0.0, "sweep_speed_x": 20.0, "sweep_step_y": 5.0,
    "y_min": 5.0, "y_max": 30.0,
    "prev_error": 0.0,
    "led_mode": "off", "brightness": 0.0, "led_active": False, "led_percent": 0,
    "register_request": None, "register_status": "准备就绪", "feat_buffer": [],
    "render_box": None, "render_miss": 0, "render_buf": deque(maxlen=15),
    "inventory_version": 0,
    "chat_history": [],
    "register_request": None, "register_status": "准备就绪", "feat_buffer": [],
    "ocr_request": None, "ocr_start_time": 0,
    "emergency_phone": "13800138000",
    "alarm_timeout_counter": 0,
    "is_calling": False,
    "lock": threading.Lock()
}


def safe_hardware_cleanup(sig=None, frame=None):
    add_log("WARN", "🛑 捕获到退出指令！正在执行硬件设备安全锁死断电...")
    state["is_running"] = False
    if servo_board is not None:
        try:
            servo_board.set_servo_angle(channel=0, angle=90); servo_board.set_pwm(LED_PWM_CHANNEL, 0, 4096)
        except:
            pass
    if sig is not None:
        time.sleep(0.2)
        sys.exit(0)


atexit.register(safe_hardware_cleanup)
signal.signal(signal.SIGINT, safe_hardware_cleanup)
signal.signal(signal.SIGTERM, safe_hardware_cleanup)


def extract_pill_feature(frame, box, rknn_feat_engine, save_debug=False):
    try:
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        box_w = x2 - x1
        box_h = y2 - y1
        shrink_x = int(box_w * 0.15)
        shrink_y = int(box_h * 0.15)
        x1 = max(0, int(x1 + shrink_x))
        y1 = max(0, int(y1 + shrink_y))
        x2 = min(w, int(x2 - shrink_x))
        y2 = min(h, int(y2 - shrink_y))
        crop_img = frame[y1:y2, x1:x2]

        if crop_img.size == 0 or crop_img.shape[0] < 20 or crop_img.shape[1] < 20: return None
        img_resized = cv2.resize(crop_img, (224, 224))
        lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        merged_lab = cv2.merge((cl, a_channel, b_channel))
        img_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)

        img_in = np.expand_dims(img_rgb, axis=0)
        outputs = rknn_feat_engine.inference(inputs=[img_in])
        if outputs is None or len(outputs) == 0: return None
        feature_vector = outputs[0].flatten()
        norm = np.linalg.norm(feature_vector)
        if norm == 0: return None
        return feature_vector / norm
    except Exception as e:
        return None


def compute_cosine_similarity(vec1, vec2): return float(np.dot(vec1, vec2))


@app.after_request
def add_header(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


def track_target_with_servo(center_x, center_y, frame_width=640, frame_height=480):
    global state
    if servo_board is None: return

    # --- X轴 (左右) 控制 ---
    setpoint_x = frame_width / 2.0
    error_x = center_x - setpoint_x
    deadzone_x = frame_width * 0.10

    if abs(error_x) > deadzone_x:
        Kp_x = 0.015
        raw_step_x = Kp_x * error_x
        step_x = max(-1.2, min(1.2, raw_step_x))
        # 注意：这里的减号或加号取决于你舵机的安装方向。如果追踪反了，把减号改成加号。
        new_angle_x = state["current_angle_x"] - step_x
        new_angle_x = max(20.0, min(160.0, new_angle_x))
        state["current_angle_x"] = new_angle_x
        servo_board.set_servo_angle(channel=0, angle=int(new_angle_x))

    # --- Y轴 (上下) 控制 ---
    setpoint_y = frame_height / 2.0
    error_y = center_y - setpoint_y
    deadzone_y = frame_height * 0.15  # Y轴死区可以稍微设大一点，防止频繁点头

    if abs(error_y) > deadzone_y:
        Kp_y = 0.015
        raw_step_y = Kp_y * error_y
        step_y = max(-1.2, min(1.2, raw_step_y))
        # 注意：同样，如果上下追踪反了，把这里的加号改成减号
        new_angle_y = state["current_angle_y"] + step_y
        new_angle_y = max(30.0, min(150.0, new_angle_y))  # 限制上下抬头的极限角度
        state["current_angle_y"] = new_angle_y
        servo_board.set_servo_angle(channel=1, angle=int(new_angle_y))


# =========================================
# 【视频流与后端状态主循环
# ==========================================
def process_voice_command(text):
    """
    核心语音意图状态机流转
    """
    global state, interaction_state
    text = text.strip()
    if not text: return

    add_log("SUCCESS", f"🎤 听到长者指令: {text}")

    # ================= 1. 紧急求助防线 =================
    if any(k in text for k in ["救命", "不舒服", "摔倒", "报警"]):
        add_log("ERROR", "🚨 触发紧急求助预案！")
        tts_speak("检测到紧急情况，系统正在为您通知家属，请保持镇定。")
        threading.Thread(target=beep).start()

        trigger_emergency_call()  # 💡 触发 4G 拨号
        return

    # ================= 2. 闹铃吃药确认闭环 =================
    if interaction_state["awaiting_alarm_confirm"]:
        if any(k in text for k in ["知道了", "吃过了", "好的", "马上"]):
            tts_speak("好的，已为您记录。祝您健康。")
            interaction_state["awaiting_alarm_confirm"] = False
            state["alarm_timeout_counter"] = 0  # 💡 清空超时计数

            # 确认后才执行真实扣减库存
            code = interaction_state["alarm_pill_code"]
            amount = interaction_state["alarm_amount"]
            try:
                conn = sqlite3.connect(SQLITE_DB_PATH)
                c = conn.cursor()
                c.execute("UPDATE pills SET inventory = MAX(0, inventory - ?) WHERE code = ?", (amount, code))
                c.execute("INSERT INTO inventory_logs (code, action, amount) VALUES (?, ?, ?)", (code, 'out', amount))
                conn.commit()
                conn.close()
                with state["lock"]:
                    state["inventory_version"] += 1
            except:
                pass
            return
        elif any(k in text for k in ["等会", "不吃"]):
            tts_speak("好的，那我过一小会儿再提醒您。")
            interaction_state["awaiting_alarm_confirm"] = False  # 进入延迟队列(可另起定时器)
            return

    # ================= 3. 多模态视觉问答 (这药是什么/怎么吃) =================
    with state["lock"]:
        curr_pill = state["current_pill"]

    if any(k in text for k in ["这是什么药", "这是什么", "什么药"]):
        if curr_pill == "none":
            tts_speak("您能把药盒往镜头前放一点吗？我没看清。")
        else:
            pill_name = PILL_INFO.get(curr_pill, {}).get("name", curr_pill)
            tts_speak(f"您手里拿的是 {pill_name}。")
        return

    if any(k in text for k in ["怎么吃", "用法"]):
        if curr_pill != "none":
            usage = PILL_INFO.get(curr_pill, {}).get("usage", "暂无说明")
            tts_speak(f"这个药的用法是：{usage}")
        else:
            tts_speak("请您先把药拿给我看一眼。")
        return

    if any(k in text for k in ["注意", "禁忌", "不能"]):
        if curr_pill != "none":
            precautions = PILL_INFO.get(curr_pill, {}).get("precautions", "暂无禁忌说明")
            tts_speak(f"注意事项：{precautions}")
        else:
            tts_speak("请让我先看看是什么药。")
        return

    # ================= 4. 寻药指令 (联动舵机) =================
    if "找" in text:
        for code, info in PILL_INFO.items():
            if info["name"] in text:
                with state["lock"]:
                    state["target_pill"] = code
                    state["servo_active"] = True
                    state["target_detect_count"] = 0
                tts_speak(f"收到，正在控制镜头为您寻找{info['name']}。")
                return
        tts_speak("抱歉，我没听清您要找什么药。")
        return

    # ================= 5. 环境控制 (免唤醒) =================
    if "太暗" in text or "开灯" in text:
        with state["lock"]:
            state["led_mode"] = "on"
            state["led_percent"] = 100
        set_led_brightness(percent=100)
        tts_speak("好的，已为您打开补光灯。")
        return
    if "关灯" in text or "太亮" in text:
        with state["lock"]:
            state["led_mode"] = "off"
            state["led_percent"] = 0
        set_led_brightness(percent=0)
        tts_speak("已为您关闭补光灯。")
        return

    # ================= 6. 库存健康查询 (带预警) =================
    if any(k in text for k in ["多少", "库存", "还有几", "完了没"]):
        target_code = None
        # 先看语音里有没有点名具体药名
        for code, info in PILL_INFO.items():
            if info["name"] in text:
                target_code = code
                break

        # 语音没点名，去读当前镜头画面(多模态)
        if not target_code:
            target_code = curr_pill

        if target_code and target_code != "none":
            conn = sqlite3.connect(SQLITE_DB_PATH)
            c = conn.cursor()
            c.execute("SELECT inventory FROM pills WHERE code=?", (target_code,))
            row = c.fetchone()
            conn.close()

            if row:
                inv = row[0]
                pill_name = PILL_INFO.get(target_code, {}).get("name", target_code)
                if inv == 0:
                    tts_speak(f"哎呀，{pill_name} 已经吃光了。需要我现在通知家人补货吗？")
                elif inv <= 3:
                    tts_speak(f"{pill_name} 只剩下 {inv} 次的量了，快吃完了，请提醒家人购买。")
                else:
                    tts_speak(f"{pill_name} 的量还很充足，药箱里还有 {inv} 次的量，您放心吃。")
        else:
            tts_speak("请问您想查哪个药的库存？您可以直接对我说名字，或者把药盒拿给我看。")
        return


def voice_worker():
    """环境麦克风常驻监听线程 (终极调试版)"""
    print("\n👉 [DEBUG 1] 语音线程成功启动，进来了！")

    if asr is None:
        print("❌ [DEBUG 2] 惨了，asr 是 None！说明大模型刚才没加载成功，我先撤了！")
        return

    print("👉 [DEBUG 3] 大模型没问题，准备设置音频参数...")
    SAMPLE_RATE = 16000
    CHUNK_DURATION = 0.1
    CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
    VOLUME_THRESHOLD = 0.003
    SILENCE_LIMIT = 1.2

    stream = asr.create_stream()
    add_log("SUCCESS", "👂 环境麦克风已进入后台持续待命...")

    try:
        print("👉 [DEBUG 4] 准备向系统申请打开物理麦克风设备...")
        with sd.InputStream(channels=1, dtype='float32', samplerate=SAMPLE_RATE) as mic:
            print("✅ [DEBUG 5] 物理麦克风打开成功！准备进入死循环...")
            audio_buffer = []
            is_recording = False
            silence_timer = 0.0

            while state["is_running"]:
                if is_speaking:
                    time.sleep(0.1)
                    if is_recording:
                        is_recording = False
                        audio_buffer = []
                    continue

                chunk, _ = mic.read(CHUNK_SAMPLES)
                chunk = chunk.flatten()
                volume = np.sqrt(np.mean(chunk ** 2))

                # 实时打印音量
                print(f"🔊 [DEBUG 6] 当前实时音量: {volume:.5f}")

                if not is_recording:
                    if volume > VOLUME_THRESHOLD:
                        is_recording = True
                        audio_buffer.append(chunk)
                        silence_timer = 0.0
                else:
                    audio_buffer.append(chunk)
                    if volume < VOLUME_THRESHOLD:
                        silence_timer += CHUNK_DURATION
                        if silence_timer >= SILENCE_LIMIT:
                            full_audio = np.concatenate(audio_buffer)
                            stream.accept_waveform(SAMPLE_RATE, full_audio)
                            asr.decode_stream(stream)
                            result = stream.result.text
                            if result and len(result) >= 2:
                                threading.Thread(target=process_voice_command, args=(result,)).start()
                            stream = asr.create_stream()
                            is_recording = False
                            audio_buffer = []
                    else:
                        silence_timer = 0.0
    except Exception as e:
        print(f"\n💥 [致命错误] 麦克风在这步崩溃了: {e}\n")
        add_log("ERROR", f"麦克风后台异常: {e}")


def camera_worker():
    global state
    fps_counter, fps_time, local_fps = 0, time.time(), 0.0
    last_sim_print_time = time.time()

    rknn_yolo = RKNNLite()
    if rknn_yolo.load_rknn(RKNN_MODEL) != 0 or rknn_yolo.init_runtime() != 0:
        add_log("ERROR", "❌ YOLO 模型加载失败");
        return

    rknn_feat = RKNNLite()
    if rknn_feat.load_rknn(FEATURE_EXTRACTOR_MODEL) != 0 or rknn_feat.init_runtime() != 0:
        add_log("ERROR", "❌ 特征提取模型加载失败");
        return

    add_log("SUCCESS", "✅ NPU 双擎架构已启动 (YOLOv8 + Feature Extractor)")

    cap = None
    for dev in [21, 0, 11, 22, 1, 2]:
        test_cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if test_cap.isOpened() and test_cap.read()[0]:
            cap = test_cap
            try:
                os.system(f"v4l2-ctl -d /dev/video{dev} -c exposure_auto=3")
                os.system(f"v4l2-ctl -d /dev/video{dev} -c power_line_frequency=0")
            except:
                pass
            break
        test_cap.release()

    if cap is None:
        add_log("ERROR", "❌ 找不到可用摄像头");
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920);
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080);
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_SHARPNESS, 12)  # 把锐度拉高，让边缘稍微清晰点
    cap.set(cv2.CAP_PROP_CONTRAST, 22)  # 提高对比度，让字更好认
    W_CAP, H_CAP = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    err_count = 0
    set_led_brightness(channel=LED_PWM_CHANNEL, percent=0)

    while state["is_running"]:
        with state["lock"]:
            is_active = (time.time() - state["last_request_time"]) < 5.0
            servo_enabled, target_pill_name, target_count = state["servo_active"], state["target_pill"], state[
                "target_detect_count"]

        if not is_active:
            time.sleep(0.2);
            cap.grab();
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            err_count += 1
            time.sleep(0.05)
            if err_count > 20:
                if cap is not None: cap.release(); cap = None
                time.sleep(1.5)
                for dev in [21, 0, 11, 22, 1, 2]:
                    test_cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                    if test_cap.isOpened() and test_cap.read()[0]:
                        cap = test_cap
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640);
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480);
                        cap.set(cv2.CAP_PROP_FPS, 60)
                        try:
                            os.system(f"v4l2-ctl -d /dev/video{dev} -c exposure_auto=1")
                            os.system(f"v4l2-ctl -d /dev/video{dev} -c exposure_absolute=300")
                            os.system(f"v4l2-ctl -d /dev/video{dev} -c power_line_frequency=0")
                        except:
                            pass
                        break
                    else:
                        test_cap.release()
                err_count = 0
            continue

        err_count = 0
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            local_fps = fps_counter
            with state["lock"]: state["fps"] = local_fps
            fps_counter, fps_time = 0, time.time()

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = cv2.mean(gray_frame)[0]

        with state["lock"]:
            state["brightness"] = round(mean_brightness, 1)
            current_mode = state["led_mode"]
            if current_mode == "on" and state["led_percent"] != 100:
                state["led_percent"] = 100;
                set_led_brightness(channel=LED_PWM_CHANNEL, percent=100);
                state["led_active"] = True
            elif current_mode == "off" and state["led_percent"] != 0:
                state["led_percent"] = 0;
                set_led_brightness(channel=LED_PWM_CHANNEL, percent=0);
                state["led_active"] = False

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_in = np.expand_dims(cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)), 0)

        t_pre = time.time()
        outputs = rknn_yolo.inference(inputs=[img_in])
        infer_ms = (time.time() - t_pre) * 1000

        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)
        frame_sim_logs = []
        target_found_in_frame, target_centered_in_frame = False, False

        main_idx = -1
        current_detected_classes = {}
        curr_det = "none"
        conf_score_render = 0.0

        try:
            all_b, all_c, all_s = yolov8_post_process(outputs, conf_threshold=CONF_THRESH)
            if all_s is not None and len(all_s) > 0:
                main_idx = int(np.argmax(all_s))
                raw_box = all_b[main_idx]
                conf_score = float(all_s[main_idx])
                raw_class = CLASSES[all_c[main_idx] % len(CLASSES)]

                sw, sh = (W_CAP / IMG_SIZE, H_CAP / IMG_SIZE)
                x1, y1 = int(raw_box[0] * sw), int(raw_box[1] * sh)
                x2, y2 = int(raw_box[2] * sw), int(raw_box[3] * sh)

                if state["render_box"] is None or state["render_miss"] > 10:
                    state["render_box"] = [x1, y1, x2, y2]
                else:
                    ob = state["render_box"]
                    if abs(x1 - ob[0]) < 100 and abs(y1 - ob[1]) < 100:
                        alpha = 0.25
                        state["render_box"] = [
                            int(alpha * x1 + (1 - alpha) * ob[0]),
                            int(alpha * y1 + (1 - alpha) * ob[1]),
                            int(alpha * x2 + (1 - alpha) * ob[2]),
                            int(alpha * y2 + (1 - alpha) * ob[3])
                        ]
                    else:
                        state["render_box"] = [x1, y1, x2, y2]
                state["render_miss"] = 0

                c_name = raw_class
                china_label = PILL_INFO.get(c_name, PILL_INFO["none"])["name"]
                is_custom = False

                if len(USER_CUSTOM_PILLS_DB) > 0 or len(BANNED_FEATURES_DB) > 0:
                    current_feat = extract_pill_feature(frame, (x1, y1, x2, y2), rknn_feat, save_debug=False)
                    if current_feat is not None:
                        best_match = None;
                        best_sim = 0.0;
                        ban_sim = 0.0
                        if len(BANNED_FEATURES_DB) > 0:
                            for ban_feat in BANNED_FEATURES_DB:
                                sim = compute_cosine_similarity(current_feat, ban_feat)
                                if sim > ban_sim: ban_sim = sim

                        for db_name, feat_list in USER_CUSTOM_PILLS_DB.items():
                            max_sim_for_pill = 0.0
                            for db_feat in feat_list:
                                sim = compute_cosine_similarity(current_feat, db_feat)
                                if sim > max_sim_for_pill: max_sim_for_pill = sim
                            if time.time() - last_sim_print_time >= 1.0: frame_sim_logs.append(
                                f"{db_name}:{max_sim_for_pill:.4f}")
                            if max_sim_for_pill > best_sim: best_sim = max_sim_for_pill; best_match = db_name

                        effective_best_sim = max(best_sim, 0.94)

                        if ban_sim > 0.99 and (ban_sim >= effective_best_sim - 0.05):
                            if time.time() - last_sim_print_time >= 1.0: add_log("WARN",
                                                                                 f"🛡️ 已静默拦截高仿干扰物 (匹配度: {ban_sim * 100:.1f}%)")
                            state["render_box"] = None;
                            state["render_buf"].clear();
                            state["render_miss"] = 999
                        else:
                            CLASS_COLORS["none"] = (0, 255, 127)
                            BASE_NOISE = 0.94
                            if best_sim > BASE_NOISE:
                                stretched_sim = (best_sim - BASE_NOISE) / (1.0 - BASE_NOISE)
                                if stretched_sim > 0.55 and stretched_sim > conf_score:
                                    c_name = best_match;
                                    china_label = f"[{best_match}]"
                                    is_custom = True;
                                    conf_score = stretched_sim
                            state["render_buf"].append(
                                {"c_name": c_name, "label": china_label, "is_custom": is_custom, "score": conf_score})
                    else:
                        state["render_buf"].append(
                            {"c_name": c_name, "label": china_label, "is_custom": False, "score": conf_score})
                else:
                    state["render_buf"].append(
                        {"c_name": c_name, "label": china_label, "is_custom": False, "score": conf_score})
            else:
                state["render_miss"] += 1

            if frame_sim_logs:
                add_log("INFO", f"比对: {' | '.join(frame_sim_logs)}")
                last_sim_print_time = time.time()

            if state["render_miss"] <= 15 and state["render_box"] is not None and len(state["render_buf"]) > 0:
                buf = state["render_buf"]
                c_names = [d["c_name"] for d in buf]
                voted_c = Counter(c_names).most_common(1)[0][0]
                voted_info = next(d for d in reversed(buf) if d["c_name"] == voted_c)
                curr_det = voted_c
                conf_score_render = voted_info["score"]
                current_detected_classes[voted_c] = conf_score_render
                rx1, ry1, rx2, ry2 = state["render_box"]
                box_color = (255, 51, 102) if voted_info["is_custom"] else CLASS_COLORS.get(voted_c,
                                                                                            CLASS_COLORS["none"])

                if servo_enabled and voted_c == target_pill_name:
                    target_found_in_frame = True
                    center_x = (rx1 + rx2) // 2
                    center_y = (ry1 + ry2) // 2

                    target_centered_in_frame = True

                    border_color = (255, 215, 0) if target_count >= LOCK_FRAMES else (255, 0, 0)
                    draw.rectangle([rx1, ry1, rx2, ry2], outline=border_color, width=4)
                    if font_engine: draw.text((rx1, ry1 - 28),
                                              f"{'✅ 已对准: ' if target_count >= LOCK_FRAMES else '🔍 寻找中: '}{voted_info['label']}",
                                              font=font_engine, fill=border_color)
                else:
                    draw.rectangle([rx1, ry1, rx2, ry2], outline=box_color, width=3)
                    if font_engine: draw.text((rx1, ry1 - 28), voted_info['label'], font=font_engine, fill=box_color)
            else:
                state["render_box"] = None;
                state["render_buf"].clear();
                curr_det = "none"

        except Exception as e:
            add_log("ERROR", f"渲染处理异常: {e}");
            curr_det = "none"

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        cv2.putText(frame, f"FPS: {local_fps}", (20, 40), 2, 0.7, (0, 255, 255), 2)

        req_name = None
        with state["lock"]:
            req_name = state["register_request"]
        if req_name and main_idx != -1 and all_s is not None and len(all_s) > 0:
            mbx1, mby1, mbx2, mby2 = all_b[main_idx]
            sw, sh = (W_CAP / IMG_SIZE, H_CAP / IMG_SIZE)
            mx1, my1 = int(mbx1 * sw), int(mby1 * sh)
            mx2, my2 = int(mbx2 * sw), int(mby2 * sh)

            if len(state["feat_buffer"]) == 0:
                add_log("INFO", f"正在采集特征 -> [{req_name}]，请保持药盒静止...")
                with state["lock"]: state["register_status"] = f"正在扫描 [{req_name}]，请拿稳..."

            feat = extract_pill_feature(frame, (mx1, my1, mx2, my2), rknn_feat, save_debug=True)

            if feat is not None:
                buf = state["feat_buffer"]
                if len(buf) == 0:
                    buf.append(feat)
                else:
                    sim_base = compute_cosine_similarity(feat, buf[0])
                    if sim_base >= 0.90: buf.append(feat)

                if len(buf) >= 10:
                    features = list(buf)
                    base_feat = features[0]
                    valid_features = [base_feat]
                    for i in range(1, len(features)):
                        if compute_cosine_similarity(base_feat, features[i]) > 0.85: valid_features.append(features[i])

                    if len(valid_features) < 6:
                        add_log("WARN", "⚠ 画面变动过大，特征采集作废，系统自动重试...")
                        state["feat_buffer"].clear()
                    else:
                        fused_feat = np.mean(valid_features, axis=0)
                        fused_feat = fused_feat / np.linalg.norm(fused_feat)

                        if req_name == "__BANNED__":
                            is_duplicate = False
                            for exist_feat in BANNED_FEATURES_DB:
                                if compute_cosine_similarity(fused_feat, exist_feat) > 0.98:
                                    is_duplicate = True;
                                    break
                            if not is_duplicate:
                                BANNED_FEATURES_DB.append(fused_feat)
                                if len(BANNED_FEATURES_DB) > 10: BANNED_FEATURES_DB.pop(0)
                                add_log("SUCCESS", f"🚫 干扰物特征录入成功 (禁止集数: {len(BANNED_FEATURES_DB)}/10)")
                        else:
                            if req_name not in USER_CUSTOM_PILLS_DB: USER_CUSTOM_PILLS_DB[req_name] = []
                            is_duplicate = False
                            for exist_feat in USER_CUSTOM_PILLS_DB[req_name]:
                                if compute_cosine_similarity(fused_feat, exist_feat) > 0.995:
                                    is_duplicate = True;
                                    break
                            if not is_duplicate:
                                USER_CUSTOM_PILLS_DB[req_name].append(fused_feat)
                                if len(USER_CUSTOM_PILLS_DB[req_name]) > 5: USER_CUSTOM_PILLS_DB[req_name].pop(0)
                                add_log("SUCCESS",
                                        f"⭐ 特征录入成功: {req_name} (当前样本数: {len(USER_CUSTOM_PILLS_DB[req_name])}/5)")

                        try:
                            save_dict = {k: np.array(v) for k, v in USER_CUSTOM_PILLS_DB.items()}
                            if len(BANNED_FEATURES_DB) > 0: save_dict["__BANNED__"] = np.array(BANNED_FEATURES_DB)
                            np.savez(DB_PATH, **save_dict)
                        except Exception as e:
                            pass

                        with state["lock"]:
                            # 无论如何，先把阶段一（取特征）的任务清空
                            state["register_request"] = None
                            state["feat_buffer"].clear()

                        # 如果是录入新药（不是录入干扰物），则开启 OCR 寻找日期的状态！
                        if req_name != "__BANNED__":
                            state["ocr_request"] = req_name
                            state["ocr_start_time"] = time.time()
                            state["register_status"] = f"🔍 正在寻找 [{req_name}] 的有效期..."
                            tts_speak("药品已记住，请您把药盒上印有生产日期或有效期的一面，对准镜头让我看一眼。")
                        else:
                            state["register_status"] = "✅ [防误报干扰物] 录入成功！"

        # 如果画面里没有目标（或者根本没点击录入），清空特征采集的缓存
        else:
            state["feat_buffer"].clear()
            if state["register_status"] != "准备就绪" and not state["register_status"].startswith("🔍") and not state[
                "register_status"].startswith("✅"):
                state["register_status"] = "准备就绪"

        # ==========================================
        # 【第四块】：全新的阶段二 (OCR 限时抓取逻辑)
        # ==========================================
        # 1. 检查当前是否处于“正在找日期”的状态
        ocr_req = None
        with state["lock"]:
            ocr_req = state.get("ocr_request", None)

        # 2. 如果处于 OCR 状态，并且 YOLO 在画面里看到了东西
        if ocr_req and main_idx != -1 and all_s is not None and len(all_s) > 0:
            time_elapsed = time.time() - state["ocr_start_time"]

            # (A) 超时判定：超过 15 秒都没扫到，优雅放弃
            if time_elapsed > 15.0:
                add_log("WARN", "⏳ 有效期扫描超时，自动退出")
                tts_speak("抱歉，没看清日期，您可以稍后手动补充。")
                with state["lock"]:
                    state["ocr_request"] = None
                    state["register_status"] = f"✅ [{ocr_req}] 录入完成 (未识别到日期)"
                    state["inventory_version"] += 1

            # (B) 没超时，疯狂调用 NPU 去看文字
            else:
                mbx1, mby1, mbx2, mby2 = all_b[main_idx]
                sw, sh = (W_CAP / IMG_SIZE, H_CAP / IMG_SIZE)
                mx1, my1 = int(mbx1 * sw), int(mby1 * sh)
                mx2, my2 = int(mbx2 * sw), int(mby2 * sh)

                # 调用我们之前定义的离线 RapidOCR 函数
                found_date = parse_expiration_date(frame, (mx1, my1, mx2, my2))

                if found_date:
                    add_log("SUCCESS", f"✨ 成功截获药品有效期: {found_date}")
                    tts_speak(f"已为您记录，该药品的有效期至 {found_date}。")

                    # 💡 写入 SQLite，实现完美闭环！
                    try:
                        conn = sqlite3.connect(SQLITE_DB_PATH)
                        c = conn.cursor()
                        c.execute("UPDATE pills SET exp_date = ? WHERE code = ?", (found_date, ocr_req))
                        conn.commit()
                        conn.close()
                    except Exception as e:
                        add_log("ERROR", f"更新有效期失败: {e}")

                    # 清理状态，通知前端刷新
                    with state["lock"]:
                        state["ocr_request"] = None
                        state["register_status"] = f"✅ [{ocr_req}] 录入成功！有效期: {found_date}"
                        state["inventory_version"] += 1

        if servo_enabled and target_pill_name != "none":
            with state["lock"]:
                if target_found_in_frame:
                    if target_centered_in_frame:
                        if state["target_detect_count"] < LOCK_FRAMES:
                            state["target_detect_count"] += 1
                            if state["target_detect_count"] == LOCK_FRAMES:
                                threading.Thread(target=beep).start()
                                add_log("SUCCESS", "🎯 目标已锁定，蜂鸣器已响应")
                    else:
                        if state["target_detect_count"] > 0: state["target_detect_count"] -= 1
                else:
                    if state["target_detect_count"] > 0: state["target_detect_count"] -= 1
                    if state["target_detect_count"] == 0 and servo_board is not None:
                        now = time.time()
                        # 初始化时间戳，防止第一次运行dt过大
                        if state["last_sweep_time"] == 0.0: state["last_sweep_time"] = now

                        dt = now - state["last_sweep_time"]
                        state["last_sweep_time"] = now
                        dt = min(dt, 0.05)  # 限制最大帧间隔，防卡顿大跳

                        # =========================
                        # 1. X轴：左右平滑扫描
                        # =========================
                        dx = state["sweep_speed_x"] * dt * state["sweep_direction_x"]
                        state["current_angle_x"] += dx

                        # 到达边界 → X轴反向，Y轴换行
                        if state["current_angle_x"] > 160.0:
                            state["current_angle_x"] = 160.0
                            state["sweep_direction_x"] = -1.0
                            state["current_angle_y"] += state["sweep_step_y"] * state["y_direction"]

                        elif state["current_angle_x"] < 20.0:
                            state["current_angle_x"] = 20.0
                            state["sweep_direction_x"] = 1.0
                            state["current_angle_y"] += state["sweep_step_y"] * state["y_direction"]

                        # =========================
                        # 2. Y轴：触达上下极限反转
                        # =========================
                        if state["current_angle_y"] > state["y_max"]:
                            state["current_angle_y"] = state["y_max"]
                            state["y_direction"] = -1.0
                        elif state["current_angle_y"] < state["y_min"]:
                            state["current_angle_y"] = state["y_min"]
                            state["y_direction"] = 1.0

                        # =========================
                        # 3. 带容错的底层硬件输出
                        # =========================
                        try:
                            servo_board.set_servo_angle(channel=0, angle=int(state["current_angle_x"]))
                            servo_board.set_servo_angle(channel=1, angle=int(state["current_angle_y"]))
                        except Exception as e:
                            pass  # 忽略 I2C 偶尔的丢包
        with state["lock"]:
            state["infer_ms"] = round(infer_ms, 1);
            state["active_pills"] = current_detected_classes
            state["current_pill"] = curr_det;
            state["current_conf"] = conf_score_render

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with state["lock"]:
            state["latest_frame"] = buf.tobytes()
        time.sleep(0.001)

    if cap is not None: cap.release(); add_log("INFO", "✅ 底层摄像头节点已安全释放")


# ====================== Flask 路由接口 =====================
@app.route("/")
def index(): return render_template_string(HTML_TEMPLATE)


@app.route("/status")
def status():
    with state["lock"]:
        state["last_request_time"] = time.time()
        multi_list = []
        for p_code, conf in state["active_pills"].items():
            d_name = p_code if p_code in USER_CUSTOM_PILLS_DB else PILL_INFO.get(p_code, PILL_INFO["none"])["name"]
            multi_list.append({"code": p_code, "name": d_name, "conf": round(conf * 100, 1)})
        return jsonify({
            "pill": state["current_pill"] if state["current_pill"] in USER_CUSTOM_PILLS_DB else
            PILL_INFO.get(state["current_pill"], PILL_INFO["none"])["name"],
            "conf": round(state["current_conf"] * 100, 1), "ms": state["infer_ms"], "fps": int(state["fps"]),
            "alert": state["alert"],
            "servo_active": state["servo_active"], "target_pill": state["target_pill"],
            "target_detect_count": state["target_detect_count"],
            "lock_frames": LOCK_FRAMES, "brightness": state["brightness"],
            "led_active": state["led_active"], "led_percent": state["led_percent"], "led_mode": state["led_mode"],
            "register_status": state["register_status"],
            "custom_db": list(USER_CUSTOM_PILLS_DB.keys()),
            "active_pills": list(state["active_pills"].keys()), "multi_detections": multi_list,
            "sys_logs": list(sys_logs),
            "inventory_version": (state["inventory_version"]),
            "chat_history": list(state["chat_history"][-30:])
        })


@app.route("/api/get_all_pills", methods=["GET"])
def get_all_pills():
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute("SELECT code, name, exp_date, usage, precautions, inventory FROM pills")
    rows = c.fetchall()
    conn.close()

    db_data = [{"code": r[0], "name": r[1], "exp_date": r[2], "usage": r[3], "precautions": r[4], "inventory": r[5]} for
               r in rows]
    return jsonify({"status": "success", "data": db_data})


@app.route("/api/update_pill_info", methods=["POST"])
def update_pill_info():
    data = request.json
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute('''REPLACE INTO pills (code, name, exp_date, usage, precautions, inventory) 
                 VALUES (?, ?, ?, ?, ?, ?)''',
              (data['code'], data['name'], data.get('exp_date', '未设置'), data.get('usage', '未设置'),
               data.get('precautions', '未设置'), int(data.get('inventory', 0))))
    conn.commit()
    conn.close()
    add_log("INFO", f"📝 药品数据库已更新: {data['name']}")
    return jsonify({"status": "success"})


# 💡 新增接口：处理存药/取药请求
@app.route("/api/inventory_action", methods=["POST"])
def inventory_action():
    data = request.json
    code = data.get('code')
    action = data.get('action')  # 'in' 或 'out'
    amount = int(data.get('amount', 1))

    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()

    if action == 'in':
        c.execute("UPDATE pills SET inventory = inventory + ? WHERE code = ?", (amount, code))
        log_msg = f"入库 +{amount}"
    elif action == 'out':
        c.execute("UPDATE pills SET inventory = MAX(0, inventory - ?) WHERE code = ?", (amount, code))
        log_msg = f"出库 -{amount}"

    c.execute("INSERT INTO inventory_logs (code, action, amount) VALUES (?, ?, ?)", (code, action, amount))
    conn.commit()
    conn.close()

    pill_name = PILL_INFO.get(code, {}).get("name", code)
    add_log("INFO", f"📦 药品库存更新: {pill_name} {log_msg}")

    return jsonify({"status": "success"})


# 💡 新增接口：获取近期进出库记录
@app.route("/api/get_inventory_logs", methods=["GET"])
def get_inventory_logs():
    code = request.args.get('code')
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute("SELECT action, amount, timestamp FROM inventory_logs WHERE code = ? ORDER BY timestamp DESC LIMIT 8",
              (code,))
    rows = c.fetchall()
    conn.close()

    log_data = [{"action": r[0], "amount": r[1], "time": r[2]} for r in rows]
    return jsonify({"status": "success", "data": log_data})


@app.route("/toggle_servo", methods=["POST"])
def toggle_servo():
    with state["lock"]:
        state["servo_active"] = not state["servo_active"];
        state["target_detect_count"] = 0
        if not state["servo_active"]:
            state["prev_error"] = 0.0;
            threading.Thread(target=smooth_reset_servo).start()
            add_log("WARN", "停止寻找，设备已复位")
        else:
            add_log("INFO", "开始自动寻找目标药品...")
    return jsonify({"status": state["servo_active"]})


@app.route("/set_led_mode", methods=["POST"])
def set_led_mode():
    data = request.json
    with state["lock"]:
        state["led_mode"] = data.get("mode", "auto");
        add_log("INFO", f"💡 补光切换: {state['led_mode'].upper()}")
    return jsonify({"status": "success"})


@app.route("/set_target", methods=["POST"])
def set_target():
    target = request.json.get("target", "none").strip()
    with state["lock"]:
        state["target_pill"], state["target_detect_count"] = target, 0
        if target == "none":
            state["prev_error"] = 0.0;
            threading.Thread(target=smooth_reset_servo).start()
            add_log("INFO", "已取消寻找任务")
        else:
            add_log("WARN", f"锁定寻找: {target}")
    return jsonify({"status": "success", "target": target})


# 💡 新增/修改接口：获取可视化图表数据 (固定横轴 14 天版)
@app.route("/api/get_chart_data", methods=["GET"])
def get_chart_data():
    try:
        conn = sqlite3.connect(SQLITE_DB_PATH)
        c = conn.cursor()

        # 1. 柱状图：当前各药品的库存量
        c.execute("SELECT code, name, inventory FROM pills WHERE inventory > 0")
        pills = c.fetchall()

        bar_names = [p[1] for p in pills]
        bar_values = [p[2] for p in pills]

        pill_info = {p[0]: {"name": p[1], "stock": p[2]} for p in pills}

        # 2. 折线图横轴：生成过去 14 天的日期列表 (YYYY-MM-DD)
        today = datetime.now()
        date_list = [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(14)]
        date_list.reverse()  # 翻转为正序：从 14天前 到 今天

        # 3. 获取过去 14 天内每天的净库存变动 (存入为正，取出为负)
        c.execute("""
            SELECT code, date(timestamp), 
                   SUM(CASE WHEN action='in' THEN amount ELSE -amount END) as net_change
            FROM inventory_logs 
            WHERE date(timestamp) >= date('now', '-14 days')
            GROUP BY code, date(timestamp)
        """)
        changes = c.fetchall()
        conn.close()

        # 整理变动数据字典: change_dict[code][date_str] = net_change
        change_dict = defaultdict(lambda: defaultdict(int))
        for code, date_str, net_change in changes:
            change_dict[code][date_str] = net_change

        # 4. 逆向推导每天的期末存量 (核心算法)
        formatted_series = {info["name"]: [] for info in pill_info.values()}

        # 起点是今天的实际库存，往回倒推
        current_stock = {code: info["stock"] for code, info in pill_info.items()}

        # 从今天倒序推到 14 天前
        reversed_dates = list(reversed(date_list))
        stock_history = {code: [] for code in pill_info.keys()}

        for d in reversed_dates:
            for code in pill_info.keys():
                # 记录当天的期末库存
                stock_history[code].append(current_stock[code])
                # 倒推前一天的期末库存：昨天的期末 = 今天的期末 - 今天的变动
                current_stock[code] -= change_dict[code][d]

        # 把记录翻转回正序 (14天前 -> 今天) 并映射给对应药名
        for code in stock_history:
            stock_history[code].reverse()
            name = pill_info[code]["name"]
            formatted_series[name] = stock_history[code]

        # 为了前端显示更美观，横轴过滤掉年份，只保留 MM-DD 格式
        display_dates = [d[5:] for d in date_list]

        return jsonify({
            "status": "success",
            "bar": {"names": bar_names, "values": bar_values},
            "line": {"times": display_dates, "series": formatted_series}
        })
    except Exception as e:
        add_log("ERROR", f"图表数据获取失败: {e}")
        return jsonify({"status": "error", "msg": str(e)})


@app.route("/api/add_alarm", methods=["POST"])
def add_alarm():
    data = request.json
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO alarms (time, code, amount) VALUES (?, ?, ?)",
              (data['time'], data['code'], int(data['amount'])))
    conn.commit()
    conn.close()
    add_log("INFO", f"⏰ 新增用药提醒：{data['time']}")
    return jsonify({"status": "success"})


@app.route("/api/get_alarms", methods=["GET"])
def get_alarms():
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, time, code, amount, is_active FROM alarms ORDER BY time ASC")
    rows = c.fetchall()
    conn.close()

    alarms = [{"id": r[0], "time": r[1], "code": r[2], "amount": r[3], "is_active": r[4]} for r in rows]
    return jsonify({"status": "success", "data": alarms})


@app.route("/api/delete_alarm", methods=["POST"])
def delete_alarm():
    aid = request.json.get("id")
    conn = sqlite3.connect(SQLITE_DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM alarms WHERE id = ?", (aid,))
    conn.commit()
    conn.close()
    return jsonify({"status": "success"})


@app.route("/register_pill", methods=["POST"])
def register_pill():
    name = request.json.get("name", "").strip()
    if name:
        with state["lock"]:
            state["register_request"] = name
            state["register_status"] = f"正在扫描 [{name}]，请拿稳..."

        # 实时插入新药品到 SQLite
        conn = sqlite3.connect(SQLITE_DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT OR IGNORE INTO pills (code, name, exp_date, usage, precautions, inventory) VALUES (?, ?, ?, ?, ?, ?)",
            (name, name, "待录入", "待录入", "待录入", 0))
        conn.commit()
        conn.close()
        with state["lock"]: state["inventory_version"] += 1

    return jsonify({"status": "success"})


@app.route("/register_banned", methods=["POST"])
def register_banned():
    with state["lock"]:
        state["register_request"] = "__BANNED__";
        state["register_status"] = "正在录入防误报特征..."
        add_log("WARN", "⚙️ 发起负样本录入请求")
    return jsonify({"status": "success"})


@app.route("/clear_db", methods=["POST"])
def clear_db():
    global USER_CUSTOM_PILLS_DB, BANNED_FEATURES_DB
    with state["lock"]:
        USER_CUSTOM_PILLS_DB = {};
        BANNED_FEATURES_DB = []
        try:
            if os.path.exists(DB_PATH): os.remove(DB_PATH)
            add_log("WARN", "🗑️ 已清空系统所有自定义数据")
        except Exception as e:
            add_log("ERROR", f"❌ 清空文件失败: {e}")
    return jsonify({"status": "success"})


@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            with state["lock"]:
                state["last_request_time"] = time.time(); f = state["latest_frame"]
            if f: yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + f + b"\r\n"
            time.sleep(0.033)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/voice_trigger", methods=["POST"])
def api_voice_trigger():
    data = request.json
    text = data.get("text", "")

    # 💡 新增：把网页上打的字当作用户语音存入记录
    with state["lock"]:
        state["chat_history"].append({"role": "user", "text": text, "time": datetime.now().strftime("%H:%M:%S")})

    threading.Thread(target=process_voice_command, args=(text,)).start()
    return jsonify({"status": "success", "msg": f"指令 [{text}] 已下发执行"})


# 💡 新增接口：网页获取当前绑定的紧急电话
@app.route("/api/get_emergency_phone", methods=["GET"])
def get_emergency_phone():
    return jsonify({"status": "success", "phone": state.get("emergency_phone", "13800138000")})


# 💡 新增接口：网页修改并保存紧急电话
@app.route("/api/update_emergency_phone", methods=["POST"])
def update_emergency_phone():
    global state
    data = request.json
    new_phone = data.get("phone", "").strip()

    if len(new_phone) != 11 or not new_phone.isdigit():
        return jsonify({"status": "error", "msg": "手机号格式不正确，必须为11位数字"})

    # 1. 更新内存状态
    with state["lock"]:
        state["emergency_phone"] = new_phone

    # 2. 持久化到 SQLite 数据库，防止断电丢失
    try:
        conn = sqlite3.connect(SQLITE_DB_PATH)
        c = conn.cursor()
        c.execute("INSERT OR REPLACE INTO system_config (key, value) VALUES ('emergency_phone', ?)", (new_phone,))
        conn.commit()
        conn.close()
        add_log("SUCCESS", f"📝 紧急联系电话已成功修改为: {new_phone}")
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "msg": f"数据库写入失败: {e}"})


# ====================== 适老化温馨多模块架构 UI ======================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>智能看护助手</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
:root { 
    --cyan: #0288d1; 
    --green: #2e7d32; 
    --card: rgba(255, 255, 255, 0.95); 
    --text-main: #334155; 
    --pink: #d81b60; 
    --gray: #64748b; 
}

body { 
    background-image: url('https://tse2.mm.bing.net/th/id/OIP.bdXHZdDUUHxdcIe-cA301QHaEJ?cb=thfvnextfalcon4&rs=1&pid=ImgDetMain&o=7&rm=3');
    background-size: cover; 
    background-position: center; 
    background-attachment: fixed;
    color: var(--text-main); 
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; 
    margin: 0; 
    padding: 0; 
    font-size: 18px; 
    overflow-x: hidden;
}

.view { 
    display: none; 
    width: 100vw; 
    height: 100vh; 
    overflow-y: auto; 
    flex-direction: column; 
}
.view.active { display: flex; }

.glass-card { 
    background: var(--card); 
    border-radius: 20px; 
    box-shadow: 0 10px 30px rgba(0,0,0,0.1); 
    padding: 40px; 
    margin: auto; 
}

.btn-large { 
    background: var(--cyan); 
    color: white; 
    border: none; 
    padding: 16px 24px; 
    font-size: 20px; 
    font-weight: bold; 
    border-radius: 12px; 
    cursor: pointer; 
    transition: 0.2s; 
    box-shadow: 0 4px 10px rgba(2, 136, 209, 0.3); 
    width: 100%; 
    margin-top: 10px; 
}
.btn-danger { background: #ef4444; box-shadow: 0 4px 10px rgba(239, 68, 68, 0.3); }
.btn-warning { background: #f59e0b; box-shadow: 0 4px 10px rgba(245, 158, 11, 0.3); }
.btn-outline { background: transparent; color: var(--cyan); border: 2px solid var(--cyan); box-shadow: none; }
.btn-large:active { transform: scale(0.96); }

.input-large { 
    width: 100%; 
    padding: 16px; 
    font-size: 18px; 
    border: 2px solid #cbd5e1; 
    border-radius: 12px; 
    box-sizing: border-box; 
    margin-bottom: 20px; 
    background: white; 
    color: var(--text-main); 
}
.input-large:focus { border-color: var(--cyan); outline: none; }

.header { 
    padding: 16px 30px; 
    background: rgba(255, 255, 255, 0.95); 
    box-shadow: 0 2px 10px rgba(0,0,0,0.05); 
    display: flex; 
    justify-content: space-between; 
    align-items: center; 
}
.brand { 
    color: var(--cyan); 
    font-weight: bold; 
    font-size: 22px; 
    display: flex; 
    align-items: center; 
    gap: 15px; 
}

.dash-container { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 20px; }
.dash-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; max-width: 1000px; width: 100%; }
.dash-card { 
    background: var(--card); 
    border-radius: 20px; 
    padding: 40px 20px; 
    text-align: center; 
    cursor: pointer; 
    box-shadow: 0 8px 20px rgba(0,0,0,0.08); 
    transition: transform 0.2s; 
    border: 2px solid transparent; 
}
.dash-card:hover { transform: translateY(-5px); border-color: var(--cyan); }
.dash-icon { font-size: 64px; margin-bottom: 20px; }
.dash-title { font-size: 24px; font-weight: bold; color: var(--text-main); margin-bottom: 10px; }
.dash-desc { font-size: 16px; color: var(--gray); }

.workspace { flex: 1; display: grid; grid-template-columns: 0.6fr 0.4fr; overflow: hidden; }
.video-panel { background: #0f172a; display: flex; align-items: center; justify-content: center; }
.video-panel img { width: 100%; height: 100%; object-fit: contain; }
.control-panel { padding: 30px; overflow-y: auto; background: rgba(248, 250, 252, 0.6); }

.app-card { 
    background: var(--card); 
    border-radius: 16px; 
    padding: 24px; 
    margin-bottom: 24px; 
    box-shadow: 0 4px 15px rgba(0,0,0,0.05); 
    border-left: 6px solid var(--cyan); 
}
.app-card h4 { margin: 0 0 20px 0; font-size: 20px; color: var(--gray); border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }

.ctrl-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px; font-size: 18px; font-weight: bold; }
.toggle-btn { background: #e2e8f0; color: var(--text-main); border: none; padding: 12px 24px; font-size: 18px; font-weight: bold; border-radius: 10px; cursor: pointer; transition: 0.2s; }
.toggle-btn.active { background: var(--green); color: white; }

.target-status { font-size: 16px; color: var(--gray); margin-top: 15px; font-weight: bold; }
.det-item { margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid #e2e8f0; }
.det-item:last-child { border-bottom: none; margin-bottom: 0; padding-bottom: 0; }
.det-name { font-size: 22px; font-weight: bold; display: flex; justify-content: space-between; align-items: center; }
.conf { height: 10px; background: #e2e8f0; border-radius: 5px; margin: 10px 0; overflow: hidden; }
.bar { height: 100%; background: var(--green); width: 0%; transition: width 0.3s; }

.tabs-header { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }
.tab-btn { flex: 1; min-width: 25%; background: #e2e8f0; color: var(--text-main); border: none; padding: 14px; font-size: 18px; font-weight: bold; border-radius: 10px; cursor: pointer; position: relative; transition: 0.2s; }
.tab-btn.active { background: var(--cyan); color: white; }
.tab-btn .badge { display: none; width: 12px; height: 12px; background: var(--pink); border-radius: 50%; position: absolute; top: 6px; right: 6px; border: 2px solid white; }
.tab-btn.detected .badge { display: block; animation: blinker 1s linear infinite; }
@keyframes blinker { 50% { opacity: 0; } }

.tab-page { display: none; font-size: 18px; line-height: 1.8; color: var(--text-main); }
.tab-page.active { display: block; }
.page-title { font-size: 24px; font-weight: bold; color: var(--cyan); margin-bottom: 15px; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }
.info-grid { display: grid; grid-template-columns: 1fr; gap: 15px; font-size: 18px; }
.info-item { background: #f1f5f9; padding: 15px; border-radius: 10px; display: flex; justify-content: space-between; align-items: center;}
.info-item b { color: var(--cyan); font-size: 20px; }

.log-box { flex: 1; background: #f8fafc; border: 2px solid #e2e8f0; border-radius: 10px; padding: 15px; overflow-y: auto; font-family: monospace; font-size: 14px; min-height: 300px; color: var(--text-main); }
.log-line { margin-bottom: 8px; line-height: 1.5; border-bottom: 1px dashed #e2e8f0; padding-bottom: 4px; }
.log-time { color: #94a3b8; margin-right: 8px; }

#custom-msg { position: fixed; top: -100px; left: 50%; transform: translateX(-50%); background: white; color: var(--text-main); padding: 20px 40px; border-radius: 12px; box-shadow: 0 10px 40px rgba(0,0,0,0.2); font-size: 20px; font-weight: bold; transition: top 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275); z-index: 9999; border-left: 6px solid var(--cyan); text-align: center; }
#custom-confirm { position: fixed; top: 0; left: 0; right: 0; bottom: 0; background: rgba(0,0,0,0.5); display: none; justify-content: center; align-items: center; z-index: 10000; }
.confirm-box { background: white; padding: 40px; border-radius: 20px; width: 400px; text-align: center; box-shadow: 0 20px 50px rgba(0,0,0,0.2); }

::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }

/* 💡 新增聊天气泡样式 */
.msg-row { display: flex; width: 100%; margin-bottom: 15px; }
.msg-user { justify-content: flex-end; }
.msg-bot { justify-content: flex-start; }
.bubble { max-width: 85%; padding: 12px 16px; border-radius: 16px; font-size: 16px; line-height: 1.5; word-wrap: break-word; }
.bubble-user { background: var(--cyan); color: white; border-bottom-right-radius: 2px; box-shadow: 0 4px 10px rgba(2, 136, 209, 0.2); }
.bubble-bot { background: white; border: 1px solid #e2e8f0; color: var(--text-main); border-bottom-left-radius: 2px; box-shadow: 0 4px 10px rgba(0,0,0,0.03); }
.msg-time { font-size: 12px; color: #94a3b8; margin-top: 6px; text-align: right; }
.msg-bot .msg-time { text-align: left; }
</style>
</head>
<body>

<div id="custom-msg">提示消息</div>
<div id="custom-confirm">
    <div class="confirm-box">
        <div style="font-size: 50px; margin-bottom: 20px;">⚠️</div>
        <div id="confirm-text" style="font-size: 22px; font-weight: bold; margin-bottom: 30px; color: var(--text-main); line-height: 1.5;">确定要执行操作吗？</div>
        <div style="display: flex; gap: 15px;">
            <button class="btn-large btn-outline" style="margin-top:0;" onclick="closeConfirm(false)">取消</button>
            <button class="btn-large btn-danger" style="margin-top:0;" onclick="closeConfirm(true)">确定</button>
        </div>
    </div>
</div>

<div id="view-login" class="view active" style="justify-content: center; align-items: center;">
    <div class="glass-card" style="width: 450px;">
        <div style="font-size: 60px; text-align: center; margin-bottom: 10px;">🏡</div>
        <h2 style="color: var(--cyan); text-align: center; font-size: 32px; margin-bottom: 10px;">智能看护助手</h2>
        <div style="color: var(--gray); text-align: center; font-size: 18px; margin-bottom: 40px;">家庭长者安全守护系统</div>

        <label style="font-weight:bold; margin-bottom:10px; display:block;">家人手机号绑定</label>
        <input type="text" id="login-phone" placeholder="请输入11位手机号" class="input-large">

        <label style="font-weight:bold; margin-bottom:10px; display:block;">短信验证码</label>
        <div style="display: flex; gap: 10px;">
            <input type="text" id="login-code" placeholder="123456" class="input-large" style="width: 60%; margin-bottom:0;">
            <button class="btn-large btn-outline" style="width: 40%; margin-top:0;" onclick="sendMockCode()">获取</button>
        </div>

        <button class="btn-large" style="margin-top: 40px;" onclick="doLogin()">进入系统</button>
    </div>
</div>

<div id="view-main" class="view" style="display: none;">
    <div class="header">
        <div class="brand">
            <button id="nav-back-btn" class="btn-large btn-outline" style="display: none; padding: 8px 16px; font-size: 16px; margin:0;" onclick="goHome()">🔙 返回首页</button>
            <span style="margin-left: 8px;">智能看护助手</span>
        </div>
        <div style="color: var(--gray); font-size: 16px;" id="top_stat">状态准备中...</div>
    </div>

    <div id="subview-dashboard" class="dash-container">
        <div class="dash-grid">
            <div class="dash-card" onclick="openModule('vision')">
                <div class="dash-icon">💊</div>
                <div class="dash-title">录入新药</div>
                <div class="dash-desc">将新买的药品放入系统记忆中</div>
            </div>
            <div class="dash-card" onclick="openModule('find')">
                <div class="dash-icon">🔍</div>
                <div class="dash-title">帮我找药</div>
                <div class="dash-desc">让摄像头自动寻找指定的药品</div>
            </div>
            <div class="dash-card" onclick="openModule('db')">
                <div class="dash-icon">📚</div>
                <div class="dash-title">药品说明书与库存</div>
                <div class="dash-desc">查看所有药品的吃法和剩余数量</div>
            </div>
            <div class="dash-card" onclick="openModule('alarm')">
                <div class="dash-icon">⏰</div>
                <div class="dash-title">定时吃药</div>
                <div class="dash-desc">设置闹钟，机器按时播报提醒</div>
            </div>
            <div class="dash-card" onclick="openModule('profile')">
                <div class="dash-icon">⚙️</div>
                <div class="dash-title">设备运行状态</div>
                <div class="dash-desc">查看当前网络与账号绑定信息</div>
            </div>
        </div>
    </div>

    <div id="subview-workspace" class="workspace" style="display: none;">
        <div class="video-panel" id="ui-video-container">
            <img src="/video_feed" id="main-video-feed">
        </div>

        <div class="control-panel" id="ui-control-container">
            <div class="app-card" id="card-alarm" style="border-left-color: #f43f5e; display: none;">
                <h4>设置用药闹钟</h4>
                <div style="display: flex; gap: 10px; margin-bottom: 20px;">
                    <input type="time" id="alarm_time" class="input-large" style="margin-bottom:0; flex: 1;">
                    <select id="alarm_pill" class="input-large" style="margin-bottom:0; flex: 1.5;">
                        <option value="pill_a">金感胶囊</option>
                        <option value="pill_b">猴耳环消炎胶囊</option>
                        <option value="pill_c">复方金银花颗粒</option>
                        <option value="pill_d">小柴胡颗粒</option>
                        <option value="pill_e">风油精</option>
                        <option value="pill_f">布洛芬</option>
                    </select>
                    <input type="number" id="alarm_amount" class="input-large" value="1" min="1" style="margin-bottom:0; flex: 0.5;">
                </div>
                <button onclick="addAlarm()" class="btn-large" style="background:#f43f5e; margin-top:0;">+ 添加提醒</button>

                <h4 style="margin-top: 30px; border-top: 2px solid #e2e8f0; padding-top: 15px;">已设置的闹钟</h4>
                <div id="alarm_list" style="margin-top: 15px;"></div>
            </div>

            <div class="app-card" id="card-detect">
                <h4>正在看着这些物品</h4>
                <div id="detection_list"><div style="color: var(--gray); font-size:20px; font-weight:bold;">请把东西放在镜头前</div></div>
            </div>

            <div class="app-card" id="card-register" style="border-left-color: var(--pink);">
                <h4>教系统认识新东西</h4>
                <input type="text" id="new_pill_name" class="input-large" placeholder="请在这里输入物品的名字..." autocomplete="off">
                <button onclick="registerNewPill()" class="btn-large" style="background: var(--pink); margin-top:0; margin-bottom: 20px;">记住这是真药</button>
                <button onclick="askConfirm('确定要告诉系统这是一个干扰物（比如手、空盒子）吗？系统以后将忽略它。', registerBanned)" class="btn-large btn-outline" style="color: #ef4444; border-color: #ef4444; margin-bottom: 20px;">标记为干扰物 (防误报)</button>
                <button onclick="askConfirm('注意：此操作将清空您之前录入的所有自定义物品，确定要清空吗？', clearDatabase)" class="btn-large btn-outline" style="color: var(--gray); border-color: #cbd5e1;">清空所有已学习的物品</button>
                <div class="target-status" id="register_status" style="color: var(--green);">准备就绪</div>
            </div>

            <div class="app-card" id="card-voice" style="border-left-color: #10b981; display: flex; flex-direction: column; height: 500px;">
                <h4 style="margin-bottom: 10px;">💬 助手对话面板</h4>
                <div style="font-size: 14px; color: var(--gray); margin-bottom: 15px;">此面板会实时显示麦克风听到的声音。您也可以直接打字发送指令。</div>

                <div id="chat-box" style="flex: 1; overflow-y: auto; background: #f8fafc; border-radius: 12px; padding: 20px; margin-bottom: 15px; border: inset 2px #e2e8f0;">
                    <div style="text-align: center; color: #cbd5e1; font-size: 14px; margin-top: 50px;">等待长者语音指令...</div>
                </div>

                <div style="display: flex; gap: 10px;">
                    <input type="text" id="voice_cmd_input" class="input-large" style="margin-bottom:0; flex: 1;" placeholder="可以说话，也可以在这里打字..." onkeypress="if(event.keyCode==13) sendVoiceCommand()">
                    <button onclick="sendVoiceCommand()" class="btn-large" style="background:#10b981; margin-top:0; width: 100px;">发送</button>
                </div>
            </div>

            <div class="app-card" id="card-actuator" style="border-left-color: #f59e0b;">
                <h4>告诉我要找什么</h4>
                <select id="target_input" class="input-large" style="margin-bottom:10px;">
                    <option value="none">-- 请点击选择要找的药品 --</option>
                    <option value="pill_a">💊 金感胶囊</option>
                    <option value="pill_b">💊 猴耳环消炎胶囊</option>
                    <option value="pill_c">💊 复方金银花颗粒</option>
                    <option value="pill_d">💊 小柴胡颗粒</option>
                    <option value="pill_e">💊 风油精</option>
                    <option value="pill_f">💊 布洛芬缓释胶囊</option>
                </select>
                <button onclick="lockTarget()" class="btn-large" style="background:#f59e0b; margin-top:0; margin-bottom:20px;">开始寻找</button>
                <div class="ctrl-row" style="border-top: 2px solid #e2e8f0; padding-top: 20px;">
                    <span>自动转动镜头寻找</span>
                    <button onclick="toggleServo()" id="servo_btn" class="toggle-btn">已关闭</button>
                </div>
                <div class="ctrl-row">
                    <span>打开补光灯</span>
                    <div style="display: flex; gap: 10px;">
                        <button id="led_btn_on" class="toggle-btn" onclick="setLedMode('on')">开</button>
                        <button id="led_btn_off" class="toggle-btn active" onclick="setLedMode('off')">关</button>
                    </div>
                </div>
                <div class="target-status" id="target_status" style="font-size:16px;">当前没有任务</div>
            </div>

            <div class="app-card" id="card-encyclopedia" style="border-left-color: #90caf9;">
                <h4>药品说明书大全</h4>
                <div class="tabs-header" id="dynamic_tabs"></div>
                <div id="dynamic_pages"></div>
            </div>

            <div class="app-card" id="card-charts" style="border-left-color: #8b5cf6; display: none;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
                    <h4 style="margin: 0; border: none; padding: 0;">📊 药箱数据看板</h4>
                    <button class="btn-large" style="width: auto; margin: 0; padding: 8px 16px; font-size: 16px; background: #8b5cf6;" onclick="renderCharts()">🔄 刷新图表</button>
                </div>
                <div id="bar_chart" style="width: 100%; height: 350px; margin-bottom: 20px; background: #f8fafc; border-radius: 12px; padding: 10px;"></div>
                <div id="line_chart" style="width: 100%; height: 350px; background: #f8fafc; border-radius: 12px; padding: 10px;"></div>
            </div>

            <div class="app-card" id="card-log" style="border-left-color: var(--gray); display: flex; flex-direction: column;">
                <h4>系统工作记录</h4>
                <div class="log-box" id="sys_log_container"></div>
            </div>

            <div class="app-card" id="card-npu" style="border-left-color: var(--green);">
                <h4>当前设备状态</h4>
                <div class="info-grid" style="margin-top: 15px; margin-bottom: 30px;">
                    <div class="info-item"><span>画面流畅度</span> <b id="fps">--</b></div>
                    <div class="info-item"><span>环境光亮度</span> <b id="ui_lux">--</b></div>
                    <div class="info-item"><span>补光灯状态</span> <b id="ui_led">--</b></div>
                </div>

                <h4 style="border-top: 2px solid #e2e8f0; padding-top: 20px;">🚨 紧急联系电话管理</h4>
                <div style="font-size: 14px; color: var(--gray); margin-bottom: 15px;">
                    当长者喊“救命”或吃药提醒超时未确认时，4G模块将自动拨打此电话。
                </div>
                <div style="display: flex; gap: 10px; margin-bottom: 20px;">
                    <input type="text" id="emergency_phone_input" class="input-large" style="margin-bottom:0; flex: 1;" placeholder="请输入11位紧急联系人手机号">
                    <button onclick="saveEmergencyPhone()" class="btn-large" style="background:var(--pink); margin-top:0; width: 120px;">保存修改</button>
                </div>

                <button onclick="askConfirm('确定要退出当前账号吗？', logout)" class="btn-large btn-danger" style="margin-top:30px;">退出登录</button>
            </div>
        </div>
    </div>
</div>

<script>
const nameMap = { "pill_a": "金感胶囊", "pill_b": "猴耳环消炎胶囊", "pill_c": "复方金银花颗粒", "pill_d": "小柴胡颗粒", "pill_e": "风油精", "pill_f": "布洛芬缓释胶囊", "none": "无目标" };
let knownCustomPills = []; 
let lastLogHtml = ""; 
let confirmCallback = null;
let localInventoryVersion = -1;

let barChartInstance = null;
let lineChartInstance = null;

function showMsg(text, isError=false) {
    const msgBox = document.getElementById("custom-msg");
    msgBox.innerText = text;
    msgBox.style.borderLeftColor = isError ? "var(--pink)" : "var(--cyan)";
    msgBox.style.color = isError ? "var(--pink)" : "var(--text-main)";
    msgBox.style.top = "40px";
    setTimeout(() => { msgBox.style.top = "-100px"; }, 3000);
}

function askConfirm(text, callback) {
    document.getElementById("confirm-text").innerText = text;
    document.getElementById("custom-confirm").style.display = "flex";
    confirmCallback = callback;
}

function closeConfirm(isConfirmed) {
    document.getElementById("custom-confirm").style.display = "none";
    if(isConfirmed && confirmCallback) confirmCallback();
    confirmCallback = null;
}

window.alert = function(text) { showMsg(text, text.includes("⚠️") || text.includes("错误") || text.includes("失败")); };

document.addEventListener("DOMContentLoaded", () => {
    const savedPhone = localStorage.getItem("medical_user_phone");
    if(savedPhone) {
        document.getElementById("view-login").classList.remove("active");
        document.getElementById("view-main").style.display = "flex";
        goHome();
    }
    loadPillDatabase();
    getEmergencyPhone(); // 💡 页面加载时自动获取绑定的紧急电话
});

function getEmergencyPhone() {
    fetch("/api/get_emergency_phone")
    .then(r => r.json())
    .then(d => {
        if(d.status === "success") {
            document.getElementById("emergency_phone_input").value = d.phone;
        }
    });
}

function saveEmergencyPhone() {
    const phoneInput = document.getElementById("emergency_phone_input");
    const phone = phoneInput.value.trim();

    if(phone.length !== 11) {
        alert("⚠️ 手机号必须为11位数字！");
        return;
    }

    fetch("/api/update_emergency_phone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone: phone })
    })
    .then(r => r.json())
    .then(d => {
        if(d.status === "success") {
            showMsg("✅ 紧急联系电话已更新并永久保存");
        } else {
            alert("❌ 错误: " + d.msg);
        }
    })
    .catch(e => {
        showMsg("网络异常，保存失败", true);
    });
}

function sendMockCode() {
    const phone = document.getElementById("login-phone").value.trim();
    if(phone.length !== 11) { alert("⚠️ 请输入正确的11位手机号码！"); return; }
    alert("✅ 验证码已发送，测试阶段随便填6位数字即可");
}

function doLogin() {
    const phone = document.getElementById("login-phone").value.trim();
    const code = document.getElementById("login-code").value.trim();
    if(phone.length !== 11 || code.length === 0) { alert("⚠️ 手机号或验证码填写有误！"); return; }
    localStorage.setItem("medical_user_phone", phone);
    document.getElementById("view-login").classList.remove("active");
    document.getElementById("view-main").style.display = "flex";
    goHome();
    showMsg("欢迎回来，系统已启动");
}

function logout() {
    localStorage.removeItem("medical_user_phone");
    document.getElementById("view-main").style.display = "none";
    document.getElementById("view-login").classList.add("active");
    document.getElementById("login-code").value = "";
    showMsg("账号已安全退出");
}

function goHome() {
    document.getElementById("subview-workspace").style.display = "none";
    document.getElementById("nav-back-btn").style.display = "none";
    document.getElementById("subview-dashboard").style.display = "flex";
}

function openModule(mod) {
    document.getElementById("subview-dashboard").style.display = "none";
    document.getElementById("subview-workspace").style.display = "grid";
    document.getElementById("nav-back-btn").style.display = "block";

    const ws = document.getElementById("subview-workspace");
    const vidPanel = document.getElementById("ui-video-container");
    document.querySelectorAll('.app-card').forEach(c => c.style.display = 'none');

    if (mod === 'vision') {
        ws.style.gridTemplateColumns = "0.6fr 0.4fr";
        vidPanel.style.display = "flex";
        document.getElementById('card-detect').style.display = 'block';
        document.getElementById('card-register').style.display = 'block';
    } else if (mod === 'find') {
        ws.style.gridTemplateColumns = "0.6fr 0.4fr";
        vidPanel.style.display = "flex";
        document.getElementById('card-actuator').style.display = 'block';
        document.getElementById('card-detect').style.display = 'block';
        document.getElementById('card-voice').style.display = 'flex'; // 显示语音面板
    } else if (mod === 'db') {
        ws.style.gridTemplateColumns = "1fr"; 
        vidPanel.style.display = "none";
        document.getElementById('card-encyclopedia').style.display = 'block';
        document.getElementById('card-charts').style.display = 'block';
        document.getElementById('card-log').style.display = 'flex';
        setTimeout(renderCharts, 200);
    } else if (mod === 'profile') {
        ws.style.gridTemplateColumns = "1fr"; 
        vidPanel.style.display = "none";
        document.getElementById('card-npu').style.display = 'block';
    } else if (mod === 'alarm') {
        ws.style.gridTemplateColumns = "1fr"; 
        vidPanel.style.display = "none";
        document.getElementById('card-alarm').style.display = 'block';
        loadAlarms();
    }
}

function switchPage(pillId) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-page').forEach(p => p.classList.remove('active'));
    document.getElementById(`btn_${pillId}`).classList.add('active');
    document.getElementById(`page_${pillId}`).classList.add('active');
}

function loadAlarms() {
    fetch("/api/get_alarms").then(r=>r.json()).then(d=>{
        if(d.status === "success") {
            let html = "";
            d.data.forEach(al => {
                let pillName = nameMap[al.code] || al.code; 
                html += `<div style="background:#fff1f2; padding:15px; border-radius:10px; margin-bottom:10px; display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:24px; font-weight:bold; color:#e11d48;">${al.time}</div>
                    <div style="font-size:18px; color:var(--text-main);">提醒服用 <b>${pillName}</b> x ${al.amount}</div>
                    <button class="btn-outline" style="border:none; color:#ef4444; cursor:pointer;" onclick="deleteAlarm(${al.id})">删除 ✖</button>
                </div>`;
            });
            document.getElementById("alarm_list").innerHTML = html || "<div style='color:var(--gray);'>暂无提醒任务</div>";
        }
    });
}

function addAlarm() {
    const time = document.getElementById("alarm_time").value;
    const code = document.getElementById("alarm_pill").value;
    const amount = document.getElementById("alarm_amount").value;
    if(!time) { alert("⚠️ 请先选择一个时间！"); return; }

    fetch("/api/add_alarm", {
        method: "POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({time, code, amount})
    }).then(r=>r.json()).then(d=>{
        if(d.status === "success") { showMsg("✅ 闹铃添加成功"); loadAlarms(); }
    });
}

function deleteAlarm(id) {
    fetch("/api/delete_alarm", {
        method: "POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({id})
    }).then(r=>r.json()).then(d=>{
        if(d.status === "success") { showMsg("已删除该提醒"); loadAlarms(); }
    });
}

function loadPillDatabase() {
    fetch("/api/get_all_pills").then(r => r.json()).then(d => {
        if(d.status === "success") {
            const tabsContainer = document.getElementById("dynamic_tabs");
            const pagesContainer = document.getElementById("dynamic_pages");
            tabsContainer.innerHTML = ""; pagesContainer.innerHTML = "";
            d.data.forEach((pill, index) => {
                const isActive = index === 0 ? "active" : "";
                tabsContainer.innerHTML += `<button class="tab-btn ${isActive}" id="btn_${pill.code}" onclick="switchPage('${pill.code}'); fetchLogs('${pill.code}')">${pill.name.substring(0,4)}<span class="badge"></span></button>`;
                pagesContainer.innerHTML += `
                <div class="tab-page ${isActive}" id="page_${pill.code}">
                    <div class="page-title">${pill.name}</div>

                    <div style="background: #e0f2fe; padding: 15px; border-radius: 10px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                        <span style="font-size:20px; font-weight:bold; color:var(--cyan)">📦 当前剩余: <span id="inv_${pill.code}">${pill.inventory}</span> 盒</span>
                        <div style="display:flex; gap:10px;">
                            <button class="btn-large" style="background:#0288d1; margin:0; padding:10px 20px; width:auto;" onclick="triggerInventory('${pill.code}', 'in')">+ 存药</button>
                            <button class="btn-large" style="background:#ef4444; margin:0; padding:10px 20px; width:auto;" onclick="triggerInventory('${pill.code}', 'out')">- 取药</button>
                        </div>
                    </div>

                    <div class="info-grid">
                        <div class="info-item"><span>⏳ 药品有效期至</span> <b style="color:var(--text-main); font-size:18px;">${pill.exp_date}</b></div>
                    </div>
                    <div style="margin-top:20px;"><b style="color:var(--green)">🟩 怎么吃：</b>${pill.usage}</div>
                    <div style="margin-top:15px; color:#f59e0b"><b>🟧 注意事项：</b>${pill.precautions}</div>

                    <div style="margin-top:25px; border-top: 2px solid #e2e8f0; padding-top: 15px;">
                        <b style="color:var(--gray)">📝 最近进出库记录：</b>
                        <div id="log_${pill.code}" style="margin-top:10px; font-size: 16px; color: var(--text-main);">正在加载记录...</div>
                    </div>
                </div>`;
            });
            if(d.data.length > 0) fetchLogs(d.data[0].code);
        }
    });
}

function triggerInventory(code, action) {
    fetch("/api/inventory_action", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code: code, action: action, amount: 1 })
    }).then(r => r.json()).then(d => {
        if(d.status === "success") {
            let invSpan = document.getElementById(`inv_${code}`);
            let current = parseInt(invSpan.innerText);
            invSpan.innerText = action === 'in' ? current + 1 : Math.max(0, current - 1);
            fetchLogs(code);
            if(document.getElementById('card-charts').style.display === 'block') {
                renderCharts();
            }
        }
    });
}

function fetchLogs(code) {
    fetch(`/api/get_inventory_logs?code=${code}`).then(r => r.json()).then(d => {
        if(d.status === "success") {
            let htmlStr = "";
            if (d.data.length === 0) {
                htmlStr = "<div style='color:#94a3b8;'>暂无记录</div>";
            } else {
                d.data.forEach(log => {
                    let isOpIn = log.action === 'in';
                    let actionText = isOpIn ? "存入 (+)" : "取出 (-)";
                    let actionColor = isOpIn ? "var(--green)" : "var(--pink)";
                    htmlStr += `<div style="display:flex; justify-content:space-between; margin-bottom:8px; border-bottom: 1px dashed #e2e8f0; padding-bottom:5px;">
                        <span>${log.time}</span>
                        <span style="font-weight:bold; color:${actionColor}">${actionText} ${log.amount}</span>
                    </div>`;
                });
            }
            const logContainer = document.getElementById(`log_${code}`);
            if (logContainer) logContainer.innerHTML = htmlStr;
        }
    });
}

function renderCharts() {
    fetch("/api/get_chart_data").then(r => r.json()).then(d => {
        if(d.status !== "success") return;

        if (!barChartInstance) barChartInstance = echarts.init(document.getElementById('bar_chart'));

        let barOption = {
            title: { text: '各药物当前剩余量', left: 'center', textStyle: { color: 'var(--text-main)' } },
            tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
            grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
            xAxis: { type: 'category', data: d.bar.names, axisLabel: { interval: 0, rotate: 15 } },
            yAxis: { type: 'value', name: '单位 (盒/粒)' },
            series: [{
                name: '当前存量', type: 'bar', barWidth: '40%',
                data: d.bar.values,
                itemStyle: {
                    color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                        { offset: 0, color: '#0ea5e9' },
                        { offset: 1, color: '#38bdf8' }
                    ]),
                    borderRadius: [5, 5, 0, 0]
                }
            }]
        };
        barChartInstance.setOption(barOption);

        if (!lineChartInstance) lineChartInstance = echarts.init(document.getElementById('line_chart'));

        let seriesArray = [];
        let legends = Object.keys(d.line.series);

        legends.forEach(drugName => {
            seriesArray.push({
                name: drugName, 
                type: 'line', 
                smooth: true,
                symbolSize: 8,
                data: d.line.series[drugName]
            });
        });

        let lineOption = {
            title: { text: '近期各药品绝对存量变化趋势', left: 'center', textStyle: { color: 'var(--text-main)' } },
            tooltip: { trigger: 'axis' },
            legend: { data: legends, top: 30 },
            grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
            xAxis: { type: 'category', boundaryGap: false, data: d.line.times },
            yAxis: { type: 'value', name: '库存总量 (盒/粒)' },
            series: seriesArray
        };
        lineChartInstance.setOption(lineOption);
    });
}

window.addEventListener('resize', function() {
    if (barChartInstance) barChartInstance.resize();
    if (lineChartInstance) lineChartInstance.resize();
});

function setLedMode(mode) { fetch("/set_led_mode", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: mode }) }).then(r => r.json()).then(() => update()); }

function registerNewPill() {
    const nameInput = document.getElementById("new_pill_name");
    const newName = nameInput.value.trim();
    if(!newName) { alert("⚠️ 请先输入要录入的物品名称！"); return; }

    fetch("/register_pill", {
        method: "POST", 
        headers: { "Content-Type": "application/json" }, 
        body: JSON.stringify({ name: newName })
    })
    .then(r => r.json())
    .then(d => { 
        if(d.status === "success") { 
            nameInput.value = ""; 
            showMsg("开始学习，请保持药盒静止...");

            // 💡 录入动作完成后，增加延迟刷新，确保数据库已写入
            setTimeout(() => {
                loadPillDatabase(); // 刷新说明书 Tab 和下拉菜单
                if(document.getElementById('card-charts').style.display === 'block') {
                    renderCharts(); // 刷新图表
                }
            }, 1000);
        } 
    });
}

function registerBanned() { fetch("/register_banned", { method: "POST" }).then(r => r.json()).then(d => showMsg("开始学习干扰物特征")); }

function clearDatabase() {
    fetch("/clear_db", { method: "POST" }).then(r => r.json()).then(d => {
        knownCustomPills = [];
        let sel = document.getElementById("target_input");
        for (let i = sel.options.length - 1; i >= 0; i--) { if (sel.options[i].text.includes("⭐")) sel.remove(i); }
        showMsg("✅ 所有自定义物品已成功清空");
    });
}

function toggleServo() { fetch("/toggle_servo", { method: "POST" }).then(r => r.json()).then(() => update()); }
function lockTarget() {
    const targetName = document.getElementById("target_input").value;
    if(!targetName || targetName === "none") { alert("⚠️ 请先在列表中选择一个药品"); return; }
    fetch("/set_target", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target: targetName }) }).then(r => r.json()).then(() => update());
}

// 💡 将模拟文本发给后端的 API 接口
function sendVoiceCommand() {
    const inputDom = document.getElementById("voice_cmd_input");
    const text = inputDom.value.trim();

    if(!text) { 
        alert("⚠️ 请先输入要模拟的语音指令！"); 
        return; 
    }

    fetch("/api/voice_trigger", {
        method: "POST", 
        headers: { "Content-Type": "application/json" }, 
        body: JSON.stringify({ text: text })
    })
    .then(r => r.json())
    .then(d => {
        if(d.status === "success") {
            inputDom.value = ""; 
        }
    })
    .catch(e => {
        showMsg("发送失败，请检查网络或后端状态", true);
    });
}
function update() {
    fetch("/status").then(r=>r.json()).then(d=>{
        // 💡 监控库存/药品数据库版本号，实现热更新
        if (localInventoryVersion === -1) {
            localInventoryVersion = d.inventory_version;
        } else if (d.inventory_version > localInventoryVersion) {
            localInventoryVersion = d.inventory_version;
            // 数据库变动（新加药/库存变了），自动刷新 UI
            loadPillDatabase(); 
            if(document.getElementById('card-charts').style.display === 'block') {
                renderCharts();
            }
            showMsg("检测到数据变动，已自动同步");
        }

        document.getElementById("top_stat").innerText = `画面更新状态：良好`;
        document.getElementById("fps").innerText = "流畅 (" + d.fps + ")";
        document.getElementById("ui_lux").innerText = d.brightness;
        document.getElementById("register_status").innerText = d.register_status || "准备就绪";

        // 补光灯状态同步
        const ledDom = document.getElementById("ui_led");
        if(d.led_active) { ledDom.innerText = `已开启 (${d.led_percent}%)`; ledDom.style.color = "var(--cyan)"; } 
        else { ledDom.innerText = "已关闭"; ledDom.style.color = "var(--gray)"; }

        ['on', 'off'].forEach(m => {
            const btn = document.getElementById(`led_btn_${m}`);
            if(btn) { 
                if(d.led_mode === m) { btn.classList.add('active'); btn.innerText = m==='on'?'已开启':'已关闭'; } 
                else { btn.classList.remove('active'); btn.innerText = m==='on'?'开':'关'; }
            }
        });

        // 系统日志滚动更新
        if (d.sys_logs && d.sys_logs.length > 0) {
            let newLogHtml = "";
            d.sys_logs.forEach(lg => { newLogHtml += `<div class="log-line"><span class="log-time">[${lg.time}]</span><span class="log-${lg.level}">[${lg.level}]</span> <span>${lg.msg}</span></div>`; });
            if (newLogHtml !== lastLogHtml) {
                const logContainer = document.getElementById("sys_log_container");
                if(logContainer) {
                    logContainer.innerHTML = newLogHtml;
                    logContainer.scrollTop = logContainer.scrollHeight;
                }
                lastLogHtml = newLogHtml;
            }
        }

        // 对话气泡实时渲染
        if (d.chat_history && d.chat_history.length > 0) {
            let chatHtml = "";
            d.chat_history.forEach(m => {
                if (m.role === 'user') {
                    chatHtml += `<div class="msg-row msg-user"><div style="display:flex; flex-direction:column; align-items:flex-end;"><div class="bubble bubble-user">${m.text}</div><div class="msg-time">长者 - ${m.time}</div></div></div>`;
                } else {
                    chatHtml += `<div class="msg-row msg-bot"><div style="display:flex; flex-direction:column; align-items:flex-start;"><div class="bubble bubble-bot">${m.text}</div><div class="msg-time">助手 - ${m.time}</div></div></div>`;
                }
            });
            const chatBox = document.getElementById("chat-box");
            if (chatBox && chatBox.innerHTML !== chatHtml) {
                chatBox.innerHTML = chatHtml;
                chatBox.scrollTop = chatBox.scrollHeight;
            }
        }

        // 动态加载自定义药品到下拉框
        if (d.custom_db && d.custom_db.length > 0) {
            let selectDropdown = document.getElementById("target_input");
            d.custom_db.forEach(customName => {
                if (!knownCustomPills.includes(customName)) {
                    knownCustomPills.push(customName); 
                    let newOption = document.createElement("option");
                    newOption.value = customName; newOption.text = `⭐ 自定义: ${customName}`;
                    selectDropdown.add(newOption);
                }
            });
        }

        // 视觉识别列表渲染
        const detList = document.getElementById("detection_list");
        if (detList) {
            if (d.multi_detections && d.multi_detections.length > 0) {
                d.multi_detections.sort((a, b) => b.conf - a.conf);
                let htmlStr = "";
                d.multi_detections.forEach(item => {
                    let isTarget = (d.servo_active && item.code === d.target_pill);
                    let color = isTarget ? "var(--pink)" : "var(--cyan)";
                    htmlStr += `<div class="det-item"><div class="det-name" style="color: ${color};">${item.name} <span style="color: var(--gray);">确认度: ${item.conf}%</span></div><div class="conf"><div class="bar" style="width: ${item.conf}%; background: ${color};"></div></div></div>`;
                });
                detList.innerHTML = htmlStr;
            } else {
                detList.innerHTML = `<div style="color: var(--gray); font-size:20px; font-weight:bold;">请把东西放在镜头前...</div>`;
            }
        }

        // 更新舵机按钮状态
        const btn = document.getElementById("servo_btn");
        if (btn) {
            if (d.servo_active) {
                btn.innerText = "正在转动寻找"; btn.classList.add("active");
                document.getElementById("target_status").innerHTML = (d.target_detect_count >= d.lock_frames) ? `✅ 锁定成功` : `🔍 正在寻找中...`;
            } else {
                btn.innerText = "已关闭转动"; btn.classList.remove("active");
                document.getElementById("target_status").innerText = "当前没有任务";
            }
        }
    }).catch(e => console.log("Status sync skipped"));
}

setInterval(update, 300); 
</script>
</body>
</html>
"""

if __name__ == "__main__":
    # 针对 RK3588 平台的双擎视觉看护系统 - 备战八月份国赛
    init_sqlite_db()

    add_log("INFO", "🚀 智能看护助手系统启动")

    if TF_CARD_DIR in DB_PATH:
        add_log("SUCCESS", f"💽 数据已安全存入外部存储卡")
    else:
        add_log("WARN", "⚠ 正在使用内置存储保存数据")

    load_custom_db()
    if len(USER_CUSTOM_PILLS_DB) > 0:
        add_log("SUCCESS", f"💾 已加载 {len(USER_CUSTOM_PILLS_DB)} 种家人自己录入的物品")
    if len(BANNED_FEATURES_DB) > 0:
        add_log("SUCCESS", f"🛡️ 已加载 {len(BANNED_FEATURES_DB)} 种防误报特征")

    worker = threading.Thread(target=camera_worker)
    worker.daemon = True
    worker.start()

    # 启动定时闹铃线程
    alarm_t = threading.Thread(target=alarm_worker)
    alarm_t.daemon = True
    alarm_t.start()

    # 启动麦克风监听线程
    voice_t = threading.Thread(target=voice_worker)
    voice_t.daemon = True
    voice_t.start()

    app.run(
        host="0.0.0.0",
        port=PORT,
        threaded=True,
        debug=False,
        use_reloader=False
    )