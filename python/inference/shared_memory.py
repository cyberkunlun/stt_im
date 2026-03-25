#!/usr/bin/env python3
"""
Python端共享内存访问模块
"""
import mmap
import os
import tempfile
from typing import Optional
import numpy as np

class SharedMemoryReader:
    """共享内存读取器"""
    
    def __init__(self, shmem_path: str):
        self.shmem_path = shmem_path
        self.mmap = None
        
    def open(self):
        """打开共享内存"""
        if not os.path.exists(self.shmem_path):
            raise FileNotFoundError(f"共享内存文件不存在: {self.shmem_path}")
        
        with open(self.shmem_path, "r+b") as f:
            self.mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        
        return self
    
    def read_audio(self, offset: int = 0, length: Optional[int] = None) -> np.ndarray:
        """读取音频数据"""
        if self.mmap is None:
            raise RuntimeError("共享内存未打开")
        
        if length is None:
            length = self.mmap.size() - offset
        
        self.mmap.seek(offset)
        audio_bytes = self.mmap.read(length)
        
        # 转换为i16，然后转换为f32
        audio_i16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        
        return audio_f32
    
    def read_bytes(self, offset: int, length: int) -> bytes:
        """读取原始字节"""
        if self.mmap is None:
            raise RuntimeError("共享内存未打开")
        
        self.mmap.seek(offset)
        return self.mmap.read(length)
    
    def close(self):
        """关闭共享内存"""
        if self.mmap:
            self.mmap.close()
            self.mmap = None
    
    def __enter__(self):
        return self.open()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

class SharedMemoryWriter:
    """共享内存写入器"""
    
    def __init__(self, size: int, use_temp_file: bool = False):
        self.size = size
        self.use_temp_file = use_temp_file
        self.file_path = None
        self.mmap = None
        
        if use_temp_file:
            # 使用临时文件
            temp_file = tempfile.NamedTemporaryFile(delete=False)
            self.file_path = temp_file.name
            temp_file.close()
            
            # 设置文件大小
            with open(self.file_path, "wb") as f:
                f.write(b'\x00' * size)
        else:
            # 使用POSIX共享内存（需要Rust端创建）
            self.file_path = None
    
    def open(self, file_path: Optional[str] = None):
        """打开共享内存"""
        if file_path:
            self.file_path = file_path
        
        if not self.file_path:
            raise ValueError("未指定共享内存文件路径")
        
        with open(self.file_path, "r+b") as f:
            self.mmap = mmap.mmap(f.fileno(), self.size, access=mmap.ACCESS_WRITE)
        
        return self
    
    def write_audio(self, audio_data: np.ndarray, offset: int = 0):
        """写入音频数据"""
        if self.mmap is None:
            raise RuntimeError("共享内存未打开")
        
        # 转换为i16
        audio_i16 = (audio_data * 32768.0).clip(-32768, 32767).astype(np.int16)
        
        # 写入数据
        self.mmap.seek(offset)
        self.mmap.write(audio_i16.tobytes())
    
    def write_bytes(self, data: bytes, offset: int = 0):
        """写入原始字节"""
        if self.mmap is None:
            raise RuntimeError("共享内存未打开")
        
        self.mmap.seek(offset)
        self.mmap.write(data)
    
    def close(self):
        """关闭共享内存"""
        if self.mmap:
            self.mmap.flush()
            self.mmap.close()
            self.mmap = None
    
    def cleanup(self):
        """清理临时文件"""
        if self.use_temp_file and self.file_path and os.path.exists(self.file_path):
            os.unlink(self.file_path)
    
    def __enter__(self):
        return self.open()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        if exc_type is not None:  # 发生异常时清理
            self.cleanup()

def read_audio_from_shmem(shmem_path: str, offset: int = 0, length: Optional[int] = None) -> np.ndarray:
    """从共享内存读取音频数据（快捷函数）"""
    with SharedMemoryReader(shmem_path) as reader:
        return reader.read_audio(offset, length)

def write_audio_to_shmem(audio_data: np.ndarray, shmem_path: str, offset: int = 0):
    """写入音频数据到共享内存（快捷函数）"""
    with SharedMemoryWriter(len(audio_data) * 2) as writer:  # i16 = 2字节
        writer.open(shmem_path)
        writer.write_audio(audio_data, offset)

# Rust FFI绑定
try:
    import ctypes
    import ctypes.util
    
    # 尝试加载Rust共享库
    lib_path = ctypes.util.find_library("distributed_stt")
    if lib_path:
        rust_lib = ctypes.CDLL(lib_path)
        
        # 定义Rust函数签名
        rust_lib.shmem_allocate.argtypes = [
            ctypes.c_char_p,  # key
            ctypes.c_size_t,  # size
        ]
        rust_lib.shmem_allocate.restype = ctypes.c_char_p
        
        rust_lib.shmem_get_path.argtypes = [ctypes.c_char_p]
        rust_lib.shmem_get_path.restype = ctypes.c_char_p
        
        rust_lib.shmem_free.argtypes = [ctypes.c_char_p]
        rust_lib.shmem_free.restype = ctypes.c_int
        
        class RustSharedMemory:
            """Rust共享内存接口"""
            
            @staticmethod
            def allocate(key: str, size: int) -> str:
                """分配共享内存"""
                key_bytes = key.encode('utf-8')
                result = rust_lib.shmem_allocate(key_bytes, size)
                return ctypes.string_at(result).decode('utf-8')
            
            @staticmethod
            def get_path(key: str) -> str:
                """获取共享内存路径"""
                key_bytes = key.encode('utf-8')
                result = rust_lib.shmem_get_path(key_bytes)
                return ctypes.string_at(result).decode('utf-8')
            
            @staticmethod
            def free(key: str) -> bool:
                """释放共享内存"""
                key_bytes = key.encode('utf-8')
                result = rust_lib.shmem_free(key_bytes)
                return result == 0
        
        RUST_SHMEM_AVAILABLE = True
    else:
        RUST_SHMEM_AVAILABLE = False
        
except ImportError:
    RUST_SHMEM_AVAILABLE = False

if __name__ == "__main__":
    # 测试代码
    print("共享内存模块加载成功")
    
    # 测试读写
    test_audio = np.random.randn(16000).astype(np.float32) * 0.01
    
    with tempfile.NamedTemporaryFile(suffix=".mmap") as tmp:
        # 写入测试
        write_audio_to_shmem(test_audio, tmp.name)
        
        # 读取测试
        read_audio = read_audio_from_shmem(tmp.name)
        
        print(f"原始音频长度: {len(test_audio)}")
        print(f"读取音频长度: {len(read_audio)}")
        print(f"最大误差: {np.max(np.abs(test_audio - read_audio))}")