#[derive(Debug, Clone, Copy)]
pub enum SampleRate {
    EightkHz,
    SixteenkHz,
}

impl From<SampleRate> for i64 {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::EightkHz => 8000,
            SampleRate::SixteenkHz => 16000,
        }
    }
}

impl From<SampleRate> for usize {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::EightkHz => 8000,
            SampleRate::SixteenkHz => 16000,
        }
    }
}

#[derive(Debug)]
pub struct VadParams {
    pub frame_size: usize,              // 毫秒, 如 32ms
    pub threshold: f32,                 // BOS 阈值, 如 0.5
    pub min_silence_duration_ms: usize, // 小于此值的静音会被合并
    pub speech_pad_ms: usize,           // 前后 padding
    pub min_speech_duration_ms: usize,  // 丢弃太短的片段
    pub max_speech_duration_s: f32,     // 强制切分阈值
    pub sample_rate: usize,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            frame_size: 32,
            threshold: 0.5,
            min_silence_duration_ms: 600,
            speech_pad_ms: 150,
            min_speech_duration_ms: 100,
            max_speech_duration_s: 20.0,
            sample_rate: 16000,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TimeStamp {
    pub start: i64,
    pub end: i64,
}

impl std::fmt::Display for TimeStamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[start:{:08}, end:{:08}]", self.start, self.end)
    }
}
