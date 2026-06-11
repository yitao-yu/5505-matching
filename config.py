import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "flickr8k")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
CAPTION_FILE = os.path.join(DATA_DIR, "text", "caption.txt")
TRAIN_SPLIT = os.path.join(DATA_DIR, "text", "train.txt")
VAL_SPLIT = os.path.join(DATA_DIR, "text", "val.txt")
TEST_SPLIT = os.path.join(DATA_DIR, "text", "test.txt")

IMAGE_ENCODER = "resnet50"
TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 512
PROJECTION_DIM = 512

IMAGE_SIZE = 224
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 256
EPOCHS = 256
LR = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 2
TEMPERATURE = 0.07

ADV_EPSILON = 4 / 255
ADV_ALPHA = 1 / 255
ADV_STEPS = 5
MIX_RATIO = 0.3
ADV_WARMUP = 64

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_FILE = os.path.join(OUTPUT_DIR, "train.log")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
