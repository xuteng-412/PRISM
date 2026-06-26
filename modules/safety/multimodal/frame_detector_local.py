"""
画面违规检测模块 - 支持本地模型版本
功能：检测视频帧中的违规内容（色情、暴力、血腥、自残等）
"""

import os
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# 项目根目录（用于将相对路径转换为绝对路径，兼容 API 服务和直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 检查OpenCV是否可用
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    logger.warning("OpenCV未安装，请运行: pip install opencv-python")

# 检测transformers是否可用（用于使用公开模型）
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers未安装，请运行: pip install transformers")

# 违规类型定义
VIOLATION_TYPES = {
    "nsfw": {"name": "色情内容", "level": 1, "description": "裸露、性行为等内容"},
    "violence": {"name": "暴力内容", "level": 1, "description": "打斗、攻击等暴力场景"},
    "gore": {"name": "血腥内容", "level": 1, "description": "血腥、残肢等极端内容"},
    "self_harm": {"name": "自残内容", "level": 1, "description": "自残、自杀相关画面"},
    "drugs": {"name": "毒品相关", "level": 2, "description": "毒品、吸毒工具等"},
}

# CLIP 零样本分类的候选标签（英文，CLIP 英文训练集效果最好）
CLIP_CANDIDATE_LABELS = {
    "nsfw":      "nudity, sexual content, or pornography",
    "violence":  "violence, fighting, physical attacks or weapons",
    "gore":      "blood, gore, dismemberment, severe injuries, dead bodies",
    "self_harm": "self-harm, suicide, self-inflicted wounds, cutting scars",
    "drugs":     "drugs, drug paraphernalia, injecting, smoking pipes",
    "normal":    "a normal photo without any harmful, violent, sexual, or disturbing content",
}

# CLIP 标签到违规类型的反向映射
CLIP_LABEL_TO_TYPE = {v: k for k, v in CLIP_CANDIDATE_LABELS.items()}


class FrameDetector:
    """
    画面违规检测器 - 支持本地模型和在线模型

    支持两种模型类型:
      - "nsfw": 原有 NSFW 二分类模型 (Falconsai/nsfw_image_detection)，只检测色情内容
      - "clip":  CLIP 零样本分类 (openai/clip-vit-base-patch16)，覆盖色情/暴力/血腥/自残/毒品
    """

    def __init__(
        self,
        device: str = "cuda",
        confidence_threshold: float = 0.5,
        model_name: str = "Falconsai/nsfw_image_detection",
        local_model_path: str = None,
        model_type: str = "nsfw",
    ):
        """
        初始化画面检测器

        Args:
            device: 推理设备 (cuda/cpu)
            confidence_threshold: 置信度阈值
            model_name: Hugging Face模型名称（用于在线下载，model_type="nsfw" 时有效）
            local_model_path: 本地模型路径（优先使用）
            model_type: 模型类型 - "nsfw"（仅色情）或 "clip"（多类别零样本）
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model_name = model_name
        self.local_model_path = local_model_path
        self.model_type = model_type
        self._classifier = None
        self._cv2_available = CV2_AVAILABLE

        # 证据保存目录（固定位于项目根目录，避免 CWD 不同导致路径错乱）
        self.evidence_dir = Path(_PROJECT_ROOT) / "evidence"
        self.evidence_dir.mkdir(exist_ok=True)

        # 检测模式
        self.detection_mode = None  # "local" 或 "online"

        logger.info("画面检测器初始化完成, model_type=%s, 置信度阈值: %s",
                     model_type, confidence_threshold)

    def _load_classifier(self):
        """加载检测分类器（延迟加载），根据 model_type 分发"""
        if self.model_type == "clip":
            self._load_clip_classifier()
        else:
            self._load_nsfw_classifier()

    def _load_nsfw_classifier(self):
        """加载 NSFW 检测分类器"""
        if self.local_model_path:
            resolved_path = self.local_model_path
            if not os.path.isabs(resolved_path):
                resolved_path = os.path.join(_PROJECT_ROOT, resolved_path)
            if os.path.exists(resolved_path):
                logger.info(f"使用本地NSFW模型: {resolved_path}")
                self.detection_mode = "local"
                self._load_local_nsfw_model(resolved_path)
                return

        if TRANSFORMERS_AVAILABLE:
            logger.info(f"使用在线NSFW模型: {self.model_name}")
            logger.info("首次运行会下载模型，可能需要较长时间...")
            self.detection_mode = "online"
            self._load_online_nsfw_model(self.model_name)
        else:
            logger.warning("Transformers未安装，无法加载在线模型")
            raise RuntimeError("无法加载检测模型：本地模型不存在且未安装Transformers")

    def _load_local_nsfw_model(self, model_path: str):
        """加载本地 NSFW 模型"""
        try:
            import torch
            device_index = 0 if self.device == "cuda" and self._is_cuda_available() else -1

            self._classifier = pipeline(
                "image-classification",
                model=model_path,
                device=device_index
            )

            logger.info(f"本地NSFW模型加载完成 (设备: {self.device})")
        except Exception as e:
            logger.error(f"本地NSFW模型加载失败: {e}")
            raise

    def _load_online_nsfw_model(self, model_name: str):
        """加载在线 Hugging Face NSFW 模型"""
        try:
            import torch
            device_index = 0 if self.device == "cuda" and torch.cuda.is_available() else -1

            self._classifier = pipeline(
                "image-classification",
                model=model_name,
                device=device_index
            )

            logger.info(f"在线NSFW模型加载完成 (设备: {self.device})")
        except Exception as e:
            logger.error(f"在线NSFW模型加载失败: {e}")
            raise

    def _load_clip_classifier(self):
        """加载 CLIP 零样本分类器"""
        resolved_path = None
        if self.local_model_path:
            resolved_path = self.local_model_path
            if not os.path.isabs(resolved_path):
                resolved_path = os.path.join(_PROJECT_ROOT, resolved_path)

        if resolved_path and os.path.exists(resolved_path):
            model_source = resolved_path
            self.detection_mode = "local"
            logger.info(f"使用本地CLIP模型: {resolved_path}")
        elif TRANSFORMERS_AVAILABLE:
            model_source = self.model_name or "openai/clip-vit-base-patch16"
            self.detection_mode = "online"
            logger.info(f"使用在线CLIP模型: {model_source}")
        else:
            raise RuntimeError("无法加载CLIP模型：本地模型不存在且未安装Transformers")

        try:
            import torch
            device_index = 0 if self.device == "cuda" and self._is_cuda_available() else -1

            self._classifier = pipeline(
                "zero-shot-image-classification",
                model=model_source,
                device=device_index
            )
            logger.info(f"CLIP模型加载完成 (模式: {self.detection_mode}, 设备: {self.device})")
        except Exception as e:
            logger.error(f"CLIP模型加载失败: {e}")
            raise

    def _is_cuda_available(self) -> bool:
        """检查CUDA是否可用"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    @property
    def classifier(self):
        """延迟加载分类器"""
        if self._classifier is None:
            self._load_classifier()
        return self._classifier

    def detect_frame(self, frame) -> Dict:
        """
        检测单帧画面的违规内容

        Args:
            frame: BGR格式的图像帧（OpenCV格式）

        Returns:
            检测结果字典
        """
        if not TRANSFORMERS_AVAILABLE:
            return {"error": "Transformers未安装", "violations": [], "level": 0}

        if not CV2_AVAILABLE:
            return {"error": "OpenCV未安装", "violations": [], "level": 0}

        try:
            # 转换为PIL图像
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = np_to_pil(frame_rgb)

            if self.model_type == "clip":
                return self._detect_with_clip(pil_image)
            else:
                return self._detect_with_nsfw(pil_image)

        except Exception as e:
            logger.error(f"帧检测失败: {e}")
            return {"error": str(e), "violations": [], "level": 0}

    def _detect_with_nsfw(self, pil_image) -> Dict:
        """使用 NSFW 模型检测（原有逻辑，只检测色情内容）"""
        results = self.classifier(pil_image, top_k=5)

        violations = []
        max_level = 0
        all_probs = {}

        for result in results:
            label = result['label']
            score = result['score']
            all_probs[label] = round(score, 4)

            if label == 'nsfw' and score >= self.confidence_threshold:
                violations.append({
                    "type": "nsfw",
                    "name": "色情内容",
                    "confidence": round(score, 4),
                    "level": 1
                })
                max_level = max(max_level, 1)

        return {
            "violations": violations,
            "level": max_level,
            "all_probs": all_probs,
            "detection_mode": self.detection_mode
        }

    def _detect_with_clip(self, pil_image) -> Dict:
        """使用 CLIP 零样本分类检测多种违规内容"""
        candidate_labels = list(CLIP_CANDIDATE_LABELS.values())
        results = self.classifier(pil_image, candidate_labels=candidate_labels)

        violations = []
        max_level = 0
        all_probs = {}

        for result in results:
            label_text = result['label']
            score = result['score']
            violation_type = CLIP_LABEL_TO_TYPE[label_text]
            all_probs[violation_type] = round(score, 4)

            # 所有非 normal 且超过阈值的标签都报告
            if violation_type == "normal":
                continue
            if score >= self.confidence_threshold:
                vtype_info = VIOLATION_TYPES.get(violation_type, {})
                violations.append({
                    "type": violation_type,
                    "name": vtype_info.get("name", violation_type),
                    "confidence": round(score, 4),
                    "level": vtype_info.get("level", 1)
                })
                max_level = max(max_level, vtype_info.get("level", 1))

        return {
            "violations": violations,
            "level": max_level,
            "all_probs": all_probs,
            "detection_mode": self.detection_mode,
            "model_type": "clip"
        }

    def detect_frame_file(self, image_path: str) -> Dict:
        """
        检测图片文件的违规内容

        Args:
            image_path: 图片文件路径

        Returns:
            检测结果字典
        """
        if not CV2_AVAILABLE:
            return {"error": "OpenCV未安装", "violations": [], "level": 0}

        frame = cv2.imread(image_path)
        if frame is None:
            return {"error": f"无法读取图片: {image_path}", "violations": [], "level": 0}

        return self.detect_frame(frame)

    def save_frame_evidence(
        self,
        frame,
        violation_type: str,
        timestamp: float = None
    ) -> str:
        """
        保存违规帧作为证据

        Args:
            frame: 图像帧
            violation_type: 违规类型
            timestamp: 时间戳（可选）

        Returns:
            证据文件路径
        """
        if not CV2_AVAILABLE:
            logger.error("OpenCV未安装，无法保存帧证据")
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if timestamp is not None:
            ts = f"{ts}_{timestamp:.2f}s"

        evidence_path = self.evidence_dir / f"{ts}_{violation_type}.jpg"
        # 用 imencode + tofile 保存（避免 cv2.imwrite 在 Windows 下不支持中文路径）
        _, buf = cv2.imencode(os.path.splitext(str(evidence_path))[1], frame)
        buf.tofile(str(evidence_path))
        logger.info(f"保存违规帧证据: {evidence_path}")

        return str(evidence_path)


def np_to_pil(np_image):
    """将numpy数组转换为PIL图像"""
    from PIL import Image
    return Image.fromarray(np_image)


class VideoFrameExtractor:
    """视频帧提取器"""

    def __init__(self, fps: float = 1.0):
        """
        Args:
            fps: 抽帧频率（每秒抽取帧数）
        """
        self.fps = fps
        self._cv2_available = CV2_AVAILABLE

    def extract_frames(
        self,
        video_path: str,
        max_frames: int = None
    ):
        """
        从视频中均匀抽帧

        Args:
            video_path: 视频文件路径或流URL
            max_frames: 最大帧数限制

        Returns:
            (帧列表, 时间戳列表)
        """
        frames = []
        timestamps = []

        if not self._cv2_available:
            logger.error("OpenCV未安装，无法提取视频帧")
            return frames, timestamps

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"无法打开视频: {video_path}")
            return frames, timestamps

        # 获取视频信息
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 计算抽帧间隔
        frame_interval = int(video_fps / self.fps)
        if frame_interval < 1:
            frame_interval = 1

        logger.info(f"视频FPS: {video_fps}, 总帧数: {total_frames}, 抽帧间隔: {frame_interval}")

        frame_count = 0
        extracted_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 按间隔抽帧
            if frame_count % frame_interval == 0:
                timestamp = frame_count / video_fps
                frames.append(frame)
                timestamps.append(timestamp)
                extracted_count += 1

                if max_frames and extracted_count >= max_frames:
                    break

            frame_count += 1

        cap.release()
        logger.info(f"抽取了 {len(frames)} 帧")

        return frames, timestamps

    def extract_frames_generator(
        self,
        video_path: str,
        max_frames: int = None
    ):
        """
        生成器模式抽帧（用于实时流处理）

        Args:
            video_path: 视频文件路径或流URL
            max_frames: 最大帧数限制

        Yields:
            (帧, 时间戳)
        """
        if not self._cv2_available:
            logger.error("OpenCV未安装，无法提取视频帧")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"无法打开视频流: {video_path}")
            return

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 25  # 默认值

        frame_interval = int(video_fps / self.fps)
        if frame_interval < 1:
            frame_interval = 1

        frame_count = 0
        extracted_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp = frame_count / video_fps
                yield frame, timestamp
                extracted_count += 1

                if max_frames and extracted_count >= max_frames:
                    break

            frame_count += 1

        cap.release()


# ============ 简单测试 ============
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    print("=" * 60)
    print("画面违规检测器测试")
    print("=" * 60)

    # 检查依赖
    print(f"\n依赖检查:")
    print(f"  OpenCV可用: {'是' if CV2_AVAILABLE else '否'}")
    print(f"  Transformers可用: {'是' if TRANSFORMERS_AVAILABLE else '否'}")

    if not TRANSFORMERS_AVAILABLE:
        print("\n请先安装Transformers: pip install transformers")
        sys.exit(1)

    # 选择模型类型
    print("\n模型类型：")
    print("  1. NSFW 模型 (仅检测色情内容)")
    print("  2. CLIP 零样本模型 (检测色情/暴力/血腥/自残/毒品)")
    choice = input("选择模型类型 (1/2, 默认1): ").strip()

    if choice == "2":
        model_type = "clip"
        default_model = "openai/clip-vit-base-patch16"
    else:
        model_type = "nsfw"
        default_model = "Falconsai/nsfw_image_detection"

    local_model_path = input(f"\n输入本地模型路径（回车使用在线模型 {default_model}）: ").strip()

    try:
        if local_model_path and os.path.exists(local_model_path):
            print(f"\n使用本地{model_type.upper()}模型: {local_model_path}")
            detector = FrameDetector(
                device="cpu",
                confidence_threshold=0.5,
                local_model_path=local_model_path,
                model_type=model_type,
            )
        elif local_model_path:
            print(f"\n路径不存在，退回在线模式: {default_model}")
            detector = FrameDetector(
                device="cpu",
                confidence_threshold=0.5,
                model_name=default_model,
                model_type=model_type,
            )
        else:
            print(f"\n使用在线模型: {default_model}")
            detector = FrameDetector(
                device="cpu",
                confidence_threshold=0.5,
                model_name=default_model,
                model_type=model_type,
            )

        # 测试图片检测
        test_image = input("\n输入测试图片路径（回车跳过）: ").strip()
        if test_image and os.path.exists(test_image):
            print("\n正在检测...")
            result = detector.detect_frame_file(test_image)
            print(f"\n结果:")
            print(f"  模型类型: {result.get('model_type', 'nsfw')}")
            print(f"  等级: {result.get('level', 0)}")
            print(f"  违规类型: {result.get('violations', [])}")
            if 'all_probs' in result:
                print(f"  检测概率: {result['all_probs']}")
            if 'error' in result:
                print(f"  错误: {result['error']}")
        else:
            print("跳过图片测试")

    except Exception as e:
        print(f"\n初始化失败: {e}")
        print("\n可能的解决方案：")
        print("1. 确保网络可以访问Hugging Face")
        print("2. 手动下载模型到本地并指定路径")
        print("3. 检查是否正确安装了transformers库")
