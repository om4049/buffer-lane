"""
Audio Processing Module - VoiceSync

Purpose:
    Handles low-level audio signal processing including noise reduction,
    normalization, and feature extraction.

Configuration Requirements:
    None. 
"""

import os
import io
import torch
import librosa
import soundfile as sf
import numpy as np
import noisereduce as nr
import scipy.signal
import shutil
import subprocess
import warnings
import uuid
from datetime import datetime
import logging
from core.logger_config import setup_logger
from core.audio.gender_identification import GenderIdentifier
import pyaudio
import threading
from collections import deque
import time

# Initialize logger
logger = setup_logger("AUDIO-PROCESSOR", "audio_proc.log")

INPUT_ARCHIVE = os.path.join(os.getcwd(), "inputs")
os.makedirs(INPUT_ARCHIVE, exist_ok=True)

class AudioProcessorService:
    """Audio processor for noise reduction and feature extraction."""
    
    def __init__(self, config: dict = {}):
        """Initialize audio processor with Silero VAD model."""

        # CPU/GPU
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")  
        logger.info(f"Initializing Audio Processing Unit on device: {self.device} ...")

        # Load Gender Identifier 
        self.gender_identifier = GenderIdentifier(config.get("gender", {}))
        
        # Load Silero VAD model
        try:
            self.vad_model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True
            )

            self.vad_model.to(self.device)
            self.vad_model.eval()

            self.get_speech_timestamps = utils[0]
            self.read_audio = utils[2]
            logger.info("VAD model loaded successfully.")
        except Exception as e:
            logger.error(f"VAD Model load failure: {e}.", exc_info=True)
            self.vad_model = None

    def read_audio_from_bytes(self, audio_bytes: bytes):
        """
        Helper to read bytes into numpy array.
        Robustly handles errors if bytes are not valid WAV.
        """
        try:
            with io.BytesIO(audio_bytes) as bio:
                data, rate = sf.read(bio)
            return data, rate
        except Exception as e:
            # If sf.read fails, it might be raw PCM or WebM that failed conversion
            logger.warning(f"sf.read failed (possibly non-WAV input): {e}")
            raise ValueError("Invalid audio format")

    def detect_voice(self, audio_path: str, threshold: float = 0.4) -> bool:
        """
        Check if audio contains speech using Silero VAD.
        Resamples 24kHz->16kHz.
        
        Args:
            audio_path: Path to the 16kHz WAV file.
            threshold: Confidence threshold (0.0 to 1.0). Higher = stricter.
            
        Returns:
            bool: True if speech is detected, False otherwise.
        """

        if not self.vad_model: return True

        try:
            # Silero utils[2] (read_audio) returns a PyTorch tensor
            wav, _ = self.read_audio(audio_path, sr=16000)
            wav_tensor = torch.tensor(wav).unsqueeze(0).to(self.device)
            
            # Returns list of dicts: [{'start': 100, 'end': 500}, ...]
            speech_timestamps = self.get_speech_timestamps(
                wav_tensor, 
                self.vad_model, 
                threshold=threshold,
                sampling_rate=16000
            )
            
            if len(speech_timestamps) > 0:
                # logger.warning(f"VAD Detect Error: {e}")
                return True
            return False

        except Exception as e:
            logger.warning(f"VAD analysis error, defaulting to speech present: {e}.")
            # Fallback to True to ensure we don't accidentally drop audio on error
            return True
        

    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio amplitude to -1dB peak.
        
        Args:
            audio (np.ndarray): Input audio data.
            
        Returns:
            np.ndarray: Normalized audio data.
        """
        try:
            peak = np.max(np.abs(audio))

            if peak > 0.01:
                return audio / peak * 0.95  
            return audio    
        except Exception as e:
            logger.erro(f"Normalization Failed{e}")
            return audio 
        
    def bandpass_filter(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Apply bandpass filter to isolate human voice frequencies: 70Hz - 11000Hz.
        Captures deep voice fundamentals and high-frequency clarity for TTS.

        Args:
            audio (np.ndarray): Input audio data.
            sr (int): Sample rate.
            
        Returns:
            np.ndarray: Filtered audio data.
        """
        try:
            sos = scipy.signal.butter(10, [70, 11000], btype='bp', fs=sr, output='sos')
            filtered = scipy.signal.sosfilt(sos, audio)
            return filtered
        except Exception as e:
            logger.warning(f"Filter failed, returning original: {e}.")
            return audio

    def remove_noise(self, input_path: str, output_path: str, mode: str = "standard") -> str:
        """
        Apply spectral gating to remove stationary noise.
        
        Args:
            input_path (str): Path to input audio file.
            output_path (str): Path to save cleaned audio.
            
        Returns:
            str: Path to the output file (original file path returned on failure).
        """
        try:
            
            # Save the raw input immediately for debugging
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_name = f"{timestamp}_input.waw"
            shutil.copy(input_path, os.path.join(INPUT_ARCHIVE, archive_name))
            

            logger.info(f"Cleaning audio: {input_path}...")
            # Load audio
            data, rate = sf.read(input_path) #sf.read is much faster
            
            # Bandpass Filter (Removes rumble and high hiss)
            filtered_data = self.bandpass_filter(data, rate)

            # Determine Aggressiveness
            if mode == "gentle":
                prop_decrease = 0.05 # Very light reduction
                thresh = 1.5
            else:
                prop_decrease = 0.15 # Standard
                thresh = 2.0

            reduced_noise = nr.reduce_noise(
                y=data, 
                sr=rate, 
                stationary=True,
                prop_decrease=prop_decrease,         
                n_std_thresh_stationary=thresh,  # voice leniency
                n_jobs=1 
            )
            if np.max(np.abs(reduced_noise)) < 0.005:
                logger.warning("Signal amplitude low post-processing. Reverting to filtered original.")
                final_audio = self.normalize_audio(filtered_data)
            else:
                final_audio = self.normalize_audio(reduced_noise) # Normalize Volume
            
            # Save denoised audio
            sf.write(output_path, final_audio, rate)
            logger.info("Noise removal completed.")
            return output_path
        except Exception as e:
            logger.error(f"Noise removal failed: {e}.", exc_info=True)
            return input_path  # Fallback to original
        
    def get_voice_metadata(self, audio_path: str) -> dict:
            """
            Analyze audio bytes to extract gender and pitch info.
            Uses a temp file because some libs require paths.
            """
            try:
                if not os.path.exists(audio_path):
                    logger.error(f"File not found: {audio_path}")
                    return {"gender_label": "unknown", "pitch": 0.0}

                label, pitch = self.gender_identifier.classify_voice(audio_path)
                return {"gender_label": label, "pitch": pitch}
            except Exception as e:
                logger.error(f"Metadata extraction failed: {e}", exc_info=True)
                return {"gender_label": "unknown", "pitch": 0.0}
            

    def remove_noise_memory(self, audio_bytes: bytes, mode: str = "standard") -> bytes:
        """
        Denoise audio directly from bytes and return bytes (WAV).
        """
        try:
            data, rate = self.read_audio_from_bytes(audio_bytes)
            
            # Filter
            filtered_data = self.bandpass_filter(data, rate)

            # Denoise
            prop_decrease = 0.05 if mode == "gentle" else 0.15
            thresh = 1.5 if mode == "gentle" else 2.0

            reduced_noise = nr.reduce_noise(
                y=data, 
                sr=rate, 
                stationary=True,
                prop_decrease=prop_decrease,         
                n_std_thresh_stationary=thresh,
                n_jobs=1 
            )
            
            if np.max(np.abs(reduced_noise)) < 0.005:
                final_audio = self.normalize_audio(filtered_data)
            else:
                final_audio = self.normalize_audio(reduced_noise)
            
            # Write back to bytes
            out_bio = io.BytesIO()
            sf.write(out_bio, final_audio, rate, format='WAV')
            return out_bio.getvalue()

        except Exception as e:
            logger.error(f"Memory noise removal failed: {e}")
            return audio_bytes 
        
    def get_voice_metadata_memory(self, audio_bytes: bytes) -> dict:
        """Analyze audio bytes for gender."""
        try:
            # Silero/Wav2Vec requires a file path or tensor.
            base_dir = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp" # Use RAM Disk for temporary file for linux, Fallback to /tmp if /dev/shm doesn't exist
            temp_path = os.path.join(base_dir, f"gender_{uuid.uuid4().hex}.wav")

            with open(temp_path, "wb") as f:
                f.write(audio_bytes)
            
            label, pitch = self.gender_identifier.classify_voice(temp_path)
            
            return {"gender_label": label, "pitch": pitch}
        except Exception as e:
            logger.error(f"Metadata extraction failed: {e}")
            return {"gender_label": "unknown", "pitch": 0.0}
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    
    def to_mono(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """ Converts stereo to mono if needed 
        Args:
            audio (np.ndarray): Input audio data.
            sr (int): Sample rate.
        Returns:
            np.ndarray: Mono audio data.
        """
        try:
            if audio is None or len(audio)==0:
                raise ValueError("Empty audio array")
            
            if audio.ndim ==2:
                audio = np.mean(audio,axis=1)

            return audio
        except Exception as e:
            logger.error(f"Mono Conversion failed{e}")
            return audio

    def resample(self, audio: np.ndarray, sr: int, TARGET_SR: int = 16000) -> np.ndarray:
        """
        Resampling audio to standard TARGET_SR = 16khz 
        
        Args:
            audio (np.ndarray): Input audio data.
            sr (int): Sample rate.
            TARGET_SR (int): Standard Sample rate/
        Returns:
            np.ndarray: Resampled audio data.
        """ 
        try:
            if sr <= TARGET_SR:
                raise ValueError("Invalid sample rate")
            
            if sr==self.target_sr:
                return audio
            
            audio = librosa.resample(
                audio.astype(np.float32),
                orig_sr=sr,
                target_sr= TARGET_SR
            )

            return audio
        except Exception as e:
            logger.error(f"Resampling Failed{e}")
            return audio

        
class StreamChunker:
    """
    StreamChunker:
    Splits incoming audio into overlapping chunks
    (30 ms window, 10ms overlap).
    """
    def __init__(self, sr:int=16000):
        self.sr = sr

        # 30ms window 
        self.window_size = int(0.03 * sr) 
        
        #10ms overlap 
        self.overlap_size = int(0.01 * sr)

        # stores leftover samples
        self.residual = np.array([], dtype=np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process for Chunking audio 

        Args:
            audio (1D Array).
        Return:
            List[] : List of Chunked audio (each length = 30ms)
        """
        try :
            if audio is None or len(audio)==0:
                return ValueError("Empty audio array")

            audio = np.concatenate([self.residual,audio])

            chunks = []
            idx = 0

            # slinding window approached used 
            while idx + self.window_size <= len(audio):
                chunk = audio[idx:idx + self.window_size]
                chunks.append(chunk)
                idx +=self.overlap_size

            self.residual = audio[idx:]

            return chunks
        except Exception as e:
            logger.error(f"Chunking of audio failed {e}")
            return []


# Ring Buffer 
class MultiLaneRingBuffer:
    def __init__(self, sample_rate=16000, buffer_seconds= 2):
        self.max_samples = sample_rate * buffer_seconds
        self._buffers = {}
        self._sample_counts = {}
        self._locks = {}
        self._global_lock = threading.Lock()

    def _init_lane_if_needed(self, lane_id :str ):
        """
        Create lane for speaker_id if needed
        """
        with self._global_lock:
            if lane_id not in self._buffers:
                self._buffers[lane_id] = deque
                self._sample_counts[lane_id] = 0
                self._locks[lane_id] = threading.Lock()

                logger.info(f"Created Ring Buffer for lane : ",lane_id)
        
        def push(self, lane_id : str , samples: np.ndarray, sample_rate: int):
            """
            Push new audio into lane
            """
            self._init_lane_if_needed(lane_id)        

            frame = {
                "samples": samples,
                "sample_rate": sample_rate,
                "timestamp":time.time()
            }
            buffer= self._buffers[lane_id]
            lock= self._locks[lane_id]

            frame_len = len(samples)

            with lock:
                #Check Overflow
                while self._sample_counts[lane_id] + frame_len > self.max_samples:
                    if not buffer:
                        break

                    dropped = buffer.popleft()
                    self._sample_counts[lane_id] -= len(dropped.samples)

                    logger.warning(
                        "Lane Overflow , dropping Old Audio",
                        lane_id
                    )

                buffer.append(frame)
                self._sample_counts[lane_id] +=frame_len

        def pop(self, lane_id: str):
            """
            Pop oldest audio frame from each lane
            """
            if lane_id not in self._buffers:
                return None
            
            buffer = self._buffers[lane_id]
            lock = self._locks[lane_id]

            with lock:
                if not buffer:
                    return None
                
                frame = buffer.popleft()
                self._sample_counts[lane_id] -= len(frame["samples"])
                return frame

class AudiCrossTalkwithTimeStamp:
    
    """
    Funtion applying Timestamp to each Chunk i.e, start and end time ,
    along with Cross talk Flaging using RMS_ENERGY Approach . 
    """

    def __init__(self, sample_rate: 16000 , energy_threshold: float=0.5):
        self.sample_rate= sample_rate
        self.energy_threshold = energy_threshold

        self.anchor_time = {}  # Real world time , representing exactly when very 1st sample of audio lane was received 
        self.processed_samples = {}
        self.current_energies = {}

    def next(self, lane_id :str , audio_data :np.ndarray):
        """
        Process audio Chunk , returns (start_time , end_time, rms_energy , Cross_talk [True / False])
        """
        hop_samples = len(audio_data)

        try:
            if not lane_id:
                return ValueError("lane_id Cannot be empty")
            
            if hop_samples == 0:
                return None
            
            # Initialize anchor time
            if lane_id not in self.anchor_time:
                self.anchor_time[lane_id] = time.time()
                self.processed_samples[lane_id] = 0

            # Calculation of start and end time 
            start_time = self.anchor_time[lane_id] + (self.processed_samples[lane_id] / self.sample_rate)
            end_time = start_time + (hop_samples / self.sample_rate)

            # Calculating RMS ENERGY for 
            rms_energy = np.sqrt(np.mean(np.square(audio_data)))
            self.current_energies[lane_id] = rms_energy

            # Simple CrossTalk Detection
            is_crosstalk = self.detect_crosstalk(lane_id , rms_energy)

            self.processed_samples[lane_id] +=hop_samples

            return {
                "start time":start_time,
                "end time":end_time,
                "RMS Energy":rms_energy,
                "Crosstalk Detection" : is_crosstalk
            }

    def detect_crosstalk(self, current_lane , current_rms ):
        """
        Function to detect CrossTalk (RMS Approach):
        If Current lane is quiter(lower RMS) than another active lane,
        it's likely Crosstalk
        """
        for other_lane,other_rms in self.current_energies.items():
            if other_lane == current_lane:
                continue

            if other_rms > (current_rms *10) and current_rms > 0:
                return True # CrossTalk Detected 
            
        return False


        