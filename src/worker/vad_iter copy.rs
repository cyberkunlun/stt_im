use crate::{silero, utils};
use std::sync::Arc;
use tokio::sync::Mutex;

const MIN_VOICED_FRAMES: usize = 3;

struct ProbFrame {
    prob: f32,
    start: usize,
    end: usize,
}

pub struct VadIter {
    silero: Arc<Mutex<silero::Silero>>,
    params: utils::VadParams,
    speeches: Vec<utils::TimeStamp>,
}

impl VadIter {
    pub fn new(silero: Arc<Mutex<silero::Silero>>, params: utils::VadParams) -> Self {
        Self {
            silero,
            params,
            speeches: Vec::new(),
        }
    }

    pub async fn process(&mut self, samples: &[i16]) -> Result<(), ort::Error> {
        self.speeches.clear();

        if samples.is_empty() {
            return Ok(());
        }

        let sr_per_ms = self.params.sample_rate / 1000;
        let frame_samples = self.params.frame_size * sr_per_ms;

        // ===== 新增：短音频 passthrough =====
        if samples.len() <= frame_samples * MIN_VOICED_FRAMES {
            self.speeches.push(utils::TimeStamp {
                start: 0,
                end: samples.len() as i64,
            });
            return Ok(());
        }

        // 1️⃣ 获取帧级概率
        let mut raw_probs = Vec::new();
        {
            let mut silero = self.silero.lock().await;
            silero.reset();

            let mut offset = 0;
            for chunk in samples.chunks_exact(frame_samples) {
                let prob = silero.calc_level(chunk)?;
                raw_probs.push(ProbFrame {
                    prob,
                    start: offset,
                    end: offset + frame_samples,
                });
                offset += frame_samples;
            }
        }

        if raw_probs.is_empty() {
            // 再次兜底
            self.speeches.push(utils::TimeStamp {
                start: 0,
                end: samples.len() as i64,
            });
            return Ok(());
        }

        // 2️⃣ BOS / EOS 合并
        let initial_segments = self.get_initial_segments(&raw_probs);

        // 3️⃣ 切分 + padding + Whisper 兜底过滤
        self.speeches =
            self.apply_smart_cut_and_filter(&raw_probs, initial_segments, samples.len());

        // 如果切分后为空，也兜底
        if self.speeches.is_empty() {
            self.speeches.push(utils::TimeStamp {
                start: 0,
                end: samples.len() as i64,
            });
        }

        Ok(())
    }

    fn get_initial_segments(&self, probs: &[ProbFrame]) -> Vec<utils::TimeStamp> {
        let mut segments: Vec<utils::TimeStamp> = Vec::new();
        let mut is_speech = false;
        let mut start_idx = 0;

        let bos = self.params.threshold;
        let eos = (self.params.threshold - 0.15).max(0.01);
        let min_silence = self.params.min_silence_duration_ms * (self.params.sample_rate / 1000);

        for (i, frame) in probs.iter().enumerate() {
            if !is_speech && frame.prob >= bos {
                is_speech = true;
                start_idx = i;
            } else if is_speech && frame.prob < eos {
                is_speech = false;
                let mut cur = utils::TimeStamp {
                    start: probs[start_idx].start as i64,
                    end: probs[i].end as i64,
                };

                if let Some(last) = segments.last_mut() {
                    if (cur.start - last.end) < min_silence as i64 {
                        last.end = cur.end;
                    } else {
                        segments.push(cur);
                    }
                } else {
                    segments.push(cur);
                }
            }
        }

        if is_speech {
            let last_end = probs.last().unwrap().end as i64;
            let cur = utils::TimeStamp {
                start: probs[start_idx].start as i64,
                end: last_end,
            };
            segments.push(cur);
        }

        segments
    }

    fn apply_smart_cut_and_filter(
        &self,
        probs: &[ProbFrame],
        segments: Vec<utils::TimeStamp>,
        total_len: usize,
    ) -> Vec<utils::TimeStamp> {
        let mut out = Vec::new();

        let max_samples =
            (self.params.max_speech_duration_s * self.params.sample_rate as f32) as i64;
        let pad = (self.params.speech_pad_ms * (self.params.sample_rate / 1000)) as i64;
        let frame_samples = self.params.frame_size * (self.params.sample_rate / 1000);

        for seg in segments {
            let mut curr_start = seg.start;

            while (seg.end - curr_start) > max_samples {
                let cut = self.find_best_cut(probs, curr_start, max_samples, frame_samples);
                if let Some(ts) = self.make_valid_ts(curr_start, cut, pad, probs, total_len) {
                    out.push(ts);
                }
                curr_start = cut;
            }

            if let Some(ts) = self.make_valid_ts(curr_start, seg.end, pad, probs, total_len) {
                out.push(ts);
            }
        }

        out
    }

    fn find_best_cut(
        &self,
        probs: &[ProbFrame],
        curr_start: i64,
        max_samples: i64,
        frame_samples: usize,
    ) -> i64 {
        let start = ((curr_start as usize + (max_samples as usize / 2)) / frame_samples)
            .min(probs.len() - 1);
        let end =
            ((curr_start as usize + max_samples as usize) / frame_samples).min(probs.len() - 1);

        let mut min_idx = start;
        let mut min_val = f32::MAX;

        for i in start..=end {
            if probs[i].prob < min_val {
                min_val = probs[i].prob;
                min_idx = i;
            }
        }

        probs[min_idx].end as i64
    }

    fn make_valid_ts(
        &self,
        start: i64,
        end: i64,
        pad: i64,
        probs: &[ProbFrame],
        total_len: usize,
    ) -> Option<utils::TimeStamp> {
        if end <= start {
            return None;
        }

        let mut voiced = 0;
        for f in probs {
            if f.start as i64 >= start && f.end as i64 <= end {
                if f.prob >= self.params.threshold {
                    voiced += 1;
                }
            }
        }

        if voiced < MIN_VOICED_FRAMES {
            return None;
        }

        let ts = utils::TimeStamp {
            start: (start - pad).max(0),
            end: (end + pad).min(total_len as i64),
        };

        let min_len =
            (self.params.min_speech_duration_ms * (self.params.sample_rate / 1000)) as i64;

        if (ts.end - ts.start) < min_len {
            None
        } else {
            Some(ts)
        }
    }

    pub fn speeches(&self) -> &[utils::TimeStamp] {
        &self.speeches
    }
}
