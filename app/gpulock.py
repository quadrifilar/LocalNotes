"""Общая блокировка GPU: Whisper и Marker вместе не помещаются в 8 ГБ."""
import threading

GPU_LOCK = threading.Lock()
